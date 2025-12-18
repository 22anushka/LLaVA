# TODO; to be cleaned

from collections import defaultdict
from typing import List, Optional
import torch
import llava.serve.Steerer2_0.config as config
import csv
import threading
from queue import Queue

from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM as parentClass


class ThreadedCSVWriter:
    """Asynchronous CSV writer using a background thread."""
    # for stats on steering gate values and gradient norms
    
    def __init__(self, filename, header):
        self.filename = filename
        self.queue = Queue()
        self.header = header
        self._thread = None
        self._start_writer()

    def _start_writer(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._write_loop, daemon=True)
            self.queue.put(('header', self.header))
            self._thread.start()

    def _write_loop(self):
        header_written = False
        while True:
            task = self.queue.get()
            if task is None:
                break

            if isinstance(task, tuple) and task[0] == 'header':
                with open(self.filename, 'w', newline='') as f:
                    csv.writer(f).writerow(task[1])
                header_written = True
            else:
                mode = 'a' if header_written else 'w'
                with open(self.filename, mode, newline='') as f:
                    writer = csv.writer(f)
                    if not header_written:
                        writer.writerow(self.header)
                        header_written = True
                    writer.writerow(task)
            self.queue.task_done()

    def enqueue(self, row):
        self.queue.put(row)

    def stop(self):
        self.queue.put(None)
        self._thread.join()


class WrapperModel(parentClass):
    def __init__(self, model_a, steerer, steeringGate, layer_id_list=list(range(0,32)), file_append="", lambda_amplify=1.0, **model_kwargs):
        super().__init__(model_a.config, flag=False, model=model_a)
        # model config and initializations
        self.config = model_a.config
        self.generation_config = model_a.generation_config
        self.steerer = steerer
        self.steeringGate = steeringGate
        self.model_a = model_a # the LLaVA model
        # different version of llava model might require accessing model_a.model

        # layer ids to attach the hooks to for the steering module
        self.layer_id_list = layer_id_list

        # type embeddings for the activation tokens
        self.type_emb = None

        # gradients for steerer and steeringGate but param.requires_grad=False for the LLaVA model.
        self.__require_grad_steerer__()
        self.__no_require_grad_llm__()

        # storing the positive activations (entailment), negative activations (contradictory) and unsteered activations
        config.entailment_layer_activations = [[] for _ in layer_id_list]
        config.contradictory_layer_activations = [[] for _ in layer_id_list]
        config.unsteered_layer_activations = [[] for _ in layer_id_list]

        # for logging L2 distance between steered and unsteered vectors + storing gate values for the layers
        self.layer_distances = defaultdict(list)
        self.steering_gate_values = defaultdict(list)
        # basically the gate value for the layer (avg)
        self.current_gate_contribution = torch.tensor(0.0, device="cuda", requires_grad=False)

        # for logging loss values for the model
        self.ce_loss = torch.tensor(0.0, device=model_a.device)

        # the filename for logging the gate values and gradient norms
        self.file_append = file_append if not None else "tester"

        # depending on the number of layers to hook on, maps the layer values to ids
        # eg: if only layer 31 is specified: {0:31} -> mainly for consistency in the data structures and accessing indices in the data structures
        self.layer_dict = {k:v for k,v in enumerate(layer_id_list)}

        # steering strength of the steerer
        self.lambda_amplify = lambda_amplify # default during training is 1.0
 
        self._initialize_csv_writers()

        # hooking the model onto the specified layers
        if not ("no_steering" in self.file_append):
            self.add_hooks(self.model_a.model.layers)
            self.add_backward_hooks(self.model_a.model.layers)


    def _initialize_csv_writers(self):
        """
        Initialize csv writers for logging gate values and gradient norms
        """
        base_path = "/projects/vision/anushka/steering/LLaVA-NeXT/internGroundTruth/LLaVA/llava/serve/Steerer2_0"
        self.gate_value_writer = ThreadedCSVWriter(
            f"{base_path}/gate_value_csvs/gate_values_all_layers_llava_{self.file_append}.csv",
            ["step", "Layer num", "Sigmoid"]
        )
        self.gradient_writer = ThreadedCSVWriter(
            f"{base_path}/grad_norms/gradient_norms_o_proj_{self.file_append}.csv",
            ["step", "layer", "grad_norm"]
        )

    def __require_grad_steerer__(self):
        """
        Setting requires_grad=True to train Steerer and SteeringGate
        """
        for param in self.steerer.parameters():
            param.requires_grad = True
        for param in self.steeringGate.parameters():
            param.requires_grad = True

    def __no_require_grad_llm__(self):
        """
        For computational benefits setting requires_grad=False for the LLaVA model since it does not require gradients
        """
        for param in self.model_a.parameters():
            param.requires_grad = False

    def add_hooks(self, hooking_module):
        """
        Main functionality -> adds hooks at the specified layers of the model, send the mapped ID to _create_layer_hook
        """
        self.handles = [
            hooking_module[layer].self_attn.o_proj.register_forward_hook(self._create_layer_hook(i))
            for i, layer in enumerate(self.layer_id_list)
        ]

    def add_backward_hooks(self, hooking_module):
        """
        Add backward hooks for the specified layer of the model, the main goal here is to log gradient norms, hence.
        """
        self.backward_handles = [
            hooking_module[layer].self_attn.o_proj.register_full_backward_hook(self._create_backward_hook(i))
            for i, layer in enumerate(self.layer_id_list)
        ]

    def _create_backward_hook(self, layer_num):
        """
        Collecting gradients with the backward hook
        layer_num: layer number collecting gradients for
        """
        def backward_hook(module, grad_input, grad_output):
            grad = grad_input[1] if len(grad_input) == 2 else grad_input[0]
            if grad is not None:
                self.gradient_writer.enqueue([
                    config.step_number, 
                    layer_num,
                    torch.norm(grad, p=2).item()
                ])
        return backward_hook
    
    def _create_layer_hook(self, layer_num):
        """
        Function calls for all hooks based on the run_type i.e. current process
        Called when forward hook is envoked
        layer_num: the layer number of the hook being activated (the mapped ID)
        """
        # entailment, contradictory, unsteered are used to cache activations for the 3 types of runs and steering_hook is used for the main steering process
        def forward_hook(module, input, output):
            if config.run_type == "entailment":
                self._entailment_hook(layer_num, output)
            elif config.run_type == "contradictory":
                self._contradictory_hook(layer_num, output)
            elif config.run_type == "unsteered":
                self._unsteered_hook(layer_num, output)
            else:
                return self._steering_hook(layer_num, module, output)
        return forward_hook

    def _entailment_hook(self, layer_num, output):
        """
        Cache entailment activations. token_index -> to get the context token (despite padding) i.e. the right most token
        """

        entailment_acts = []
        for batch_idx, last_token in enumerate(config.token_index):
            entailment_acts.append(
                output[batch_idx][last_token]
            )
        config.entailment_layer_activations[layer_num] = torch.stack(entailment_acts)

    def _contradictory_hook(self, layer_num, output):
        """
        Cache contradictory activations. token_index -> to get the context token (despite padding) i.e. the right most token
        """

        contradictory_acts = []
        for batch_idx, last_token in enumerate(config.token_index):
            contradictory_acts.append(
                output[batch_idx][last_token]
            )
        config.contradictory_layer_activations[layer_num] = torch.stack(contradictory_acts)

    def _unsteered_hook(self, layer_num, output):
        """
            Cache unsteered activations. Want activations for all tokens being processed.
        """
        config.unsteered_layer_activations[layer_num] = output


    def create_mask(self, emb_dim):
        """
        Creates mask to mask out the image tokens and the prompt tokens so that steering does not effect these tokens in particular.
        emb_dim: the dimensions of the embeddings
        """
        # config.mask_tokens hold the labels -> information about the tokens to ignore, i.e. where label=-1
        dim1, dim2 = config.mask_tokens.shape
        device = config.mask_tokens.device
        # label tokens do not account for the image tokens
        # add the number of image tokens = 575 (for llava) since one token replaces the special image token
        new_mask = torch.cat((torch.full((dim1, config.num_img_tokens-1), -100).bool().to(device), config.mask_tokens), dim = -1)  # dim = -1 since it is along the sequence length
        new_mask_expanded = new_mask.unsqueeze(-1).expand(-1, -1, emb_dim) # expand along dimension
        return (new_mask_expanded != -100).bool()


    def _process_steerer_input(self, original, layer_num, type_emb):
        """
        Prepares the inputs for the steerer and partially for the steeringGate
        original: the current model activations
        layer_num: the layer number we are dealing with (the mapped ID)
        type_emb: the type embeddings for the activations
        """
        batch_size, token_seq_size, act_size = original.shape
        concatenated_outputs = []
        device = original.device

        for i in range(batch_size):
            ela = config.entailment_layer_activations[layer_num][i].unsqueeze(0) # positive activations
            cla = config.contradictory_layer_activations[layer_num][i].unsqueeze(0) # negative activations
            ula = config.unsteered_layer_activations[layer_num][i] # unsteered

            # add type embeddings here
            oga = original[i] + type_emb[0].repeat(token_seq_size, 1)
            ula = ula + type_emb[1].repeat(ula.shape[0], 1)
            ela = ela + type_emb[2]
            cla = cla + type_emb[3]
        
            concatenated_outputs.append(torch.cat((oga, ula, ela, cla))) # s, u, p, n

        return torch.stack(concatenated_outputs).to(device)
    
    def _process_steering_gate_input(self, original, layer_num):
        """
        Prepares the inputs for the steeringGate
        original: the current model activations
        steering_vec: the calculated steered tokens
        original_aux: the activations calculated for pos and neg from _process_steerer_input
        """
        batch_size, token_seq_size, act_size = original.shape
        entailment_tensor = config.entailment_layer_activations[layer_num].unsqueeze(1)  # Convert list to tensor
        contradictory_tensor = config.contradictory_layer_activations[layer_num].unsqueeze(1)  # Convert list to tensor
        entailment_tensor, contradictory_tensor = entailment_tensor.expand(batch_size, token_seq_size, act_size), contradictory_tensor.expand(batch_size, token_seq_size, act_size)

        return entailment_tensor, contradictory_tensor


    def _steering_hook(self, layer_num, module, output):
        """
        The main steering hook that calculates the steeringvector and steeringgate values to steer the incoming activations in the layer
        layer_num: current layer we are steering (the mapped ID)
        output: current activations from the model
        """          

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            batch_size, token_seq_size, act_size = output.shape
            # retrieving the type embeddings for the activations
            type_emb = self.steerer.type_embeddings(torch.tensor([0, 1, 2, 3, 4], device=output.device))

            # get steerer inputs
            aux_input= self._process_steerer_input(output, layer_num, type_emb)
            output_new = output + type_emb[0].repeat(batch_size, token_seq_size, 1)

            # calculate steering vector
            steering_vec = self.steerer(q=output_new, k=aux_input, v=aux_input)
            
            # get steeringGate inputs
            e_tensor, c_tensor = self._process_steering_gate_input(output, layer_num, type_emb)

            # calculate steering gate value
            steering_gate = self.steeringGate(steering_vec, e_tensor, c_tensor)
        
        if config.isEval and not config.isTrain:
            # if in eval mode: i.e. for generation, only the last token needs to be steered because the rest of the tokens form a part of the kv-cache
            # so, we create a mask such that only the last token gets steered
            mask = torch.zeros(output.shape).to(output.device)
            mask[:, -1:, ]  = torch.tensor(1.0, device=output.device)
            mask = mask[:, -1:, ]            
        else:
            # if in train mode or eval under train mode
            # create mask for the image and prompt tokens -> should not be steered
            mask = self.create_mask(output.shape[-1])
       
        steer = output + self.lambda_amplify * (steering_gate * (mask*steering_vec))

        with torch.no_grad():
            self.current_gate_contribution = self.current_gate_contribution + torch.abs(steering_gate).mean()

            mean_gate = steering_gate.mean().item()

            self.steering_gate_values[layer_num].append(mean_gate)

            self.gate_value_writer.enqueue([config.step_number, layer_num, mean_gate])
            self._record_activation_distances(layer_num, steer)

        return steer

    def _record_activation_distances(self, layer_num, steer):
        """
        Takes in layer number and steerer activation to calculate L2 distance between the steered and unsteered actvivations
        """
        actual_layer = self.layer_dict[layer_num]
        ula = config.unsteered_layer_activations[layer_num].to(steer.device)
        distance = torch.norm(ula - steer, p=2).mean().item()
        self.layer_distances[actual_layer].append(distance)

    def get_model(self):
        """
        overriding the get_model function from LLaVA to only return the LLaVA model, not the whole wrapper model - to keep functionalities intact
        """
        return self.model_a.get_model()

    def get_last_token_index(self, batch):
        """
        Retrive indices of the last token, considering the batches have padding in them, to get the right context token, need to cache activations of only the last (context) token
        """
        inverted_mask = 1 - batch["attention_mask"].int()
        first_pad_index = torch.argmax(inverted_mask, dim=1)

        # Handle sequences with no padding
        sequence_length = batch["attention_mask"].size(1)
        no_padding_mask = batch["attention_mask"].sum(dim=1) == sequence_length
        first_pad_index = torch.where(
            no_padding_mask, torch.tensor(sequence_length), first_pad_index
        )

        return first_pad_index - 1 + config.num_img_tokens - 1 # the activations will include the image tokens as well, i.e. for llava - 576 tokens
    

    def forward(self, 
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        images: Optional[torch.FloatTensor] = None,
        image_sizes: Optional[List[List[int]]] = None,
        return_dict: Optional[bool] = None,
        cache_position=None,
        ):
        """
        Overriding LLaVA's forward pass to facilitate the steering process
        """

        inputs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            output_attentions=True,
            output_hidden_states=output_hidden_states,
            images=images,
            image_sizes=image_sizes,
            return_dict=return_dict,
            cache_position=cache_position,
            )
        

        # to determine the correct right-most token for the positive and negative prompts especially in a batch
        # for evaluation, since the batch size is 1, we need only the last token
        if config.run_type == "entailment" or config.run_type == "contradictory":
            config.token_index = self.get_last_token_index(inputs)
            
        # actual forward pass
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):         
            # reset checkpoints if running for main (main = steered forward pass, not caching activations)
            self.current_gate_contribution.zero_()

            if config.isEval and not config.isTrain and config.run_type=="main":
                config.run_type="unsteered"
                outputs = self.model_a(**inputs)
                config.run_type="main"

            # calling forward on the LLaVA i.e. parent model
            outputs = self.model_a(**inputs)
        
        return outputs

    def reset_for_checkpointing(self):
        # if you need this method to reset values for the main model run
        pass

    def remove_handles(self):
        """
        Remove all hooked handles
        """
        for handle in self.handles + self.backward_handles:
            handle.remove()