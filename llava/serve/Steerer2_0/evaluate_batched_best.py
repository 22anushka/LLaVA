"""
Files that had to be modified to make batched inference work:
llava_llama in language modeling under models
"""
from accelerate.utils import set_seed
import argparse
import torch
import os
import json
from tqdm import tqdm
import transformers
from dataclasses import dataclass, field
from typing import List, Tuple
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, process_images, get_model_name_from_path
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import math


import os
import sys
from docx import Document
from docx.shared import Inches
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
from PIL import Image

import torch
import torch.nn.functional as F

from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
from transformers import AutoProcessor

import llava.serve.Steerer2_0.config as config
from llava.serve.Steerer2_0.WrapperModel_llava import WrapperModel
from llava.serve.Steerer2_0.Steerer_llava_dim_2 import Steerer, SteeringGate

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.mm_utils import process_images, tokenizer_image_token, get_model_name_from_path

tqdm.pandas()
torch.manual_seed(42)

# Custom dataset class
# for inputsE, inputsC we want right hand side tokenizer padding

class CustomDataset(Dataset):
    def __init__(self, questions, image_folder, tokenizer, image_processor, model_config):
        self.questions = questions
        self.image_folder = image_folder
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model_config = model_config
        

    def _return_prompt_(self, user):
        conv_mode = "llava_v1" # predetermined
        conv = conv_templates[conv_mode].copy()
        conv.append_message(conv.roles[0], user)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        return prompt

    def __getitem__(self, index):
        line = self.questions[index]
        image_file = line["image_id"]
        qs = line["task"]
        pos = line["pos"]
        neg = line["neg"]
        if self.model_config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
            pos = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + pos
            neg = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + neg
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs
            pos = DEFAULT_IMAGE_TOKEN + '\n' + pos
            neg = DEFAULT_IMAGE_TOKEN + '\n' + neg
            

        prompt = self._return_prompt_(qs)
        prompt_pos = self._return_prompt_(pos)
        prompt_neg = self._return_prompt_(neg)

        image = Image.open(os.path.join(self.image_folder, image_file)).convert('RGB')
        # image = Image.open(image_file).convert('RGB')
        # same for pos neg, etc.
        image_tensor = process_images([image], self.image_processor, self.model_config)[0]

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
        input_ids_E = tokenizer_image_token(prompt_pos, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
        input_ids_C = tokenizer_image_token(prompt_neg, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')

        return index, input_ids, image_tensor, input_ids_E, input_ids_C

    def __len__(self):
        return len(self.questions)


@dataclass
class DataCollatorForVisualTextGeneration:
    def __init__(self, tokenizer, num_generations=1):
        self.tokenizer=tokenizer
        self.num_generations=num_generations

    def pad_sequence(self, input_ids, batch_first, padding_value):
        # to be modified to return input_idsE, input_idsC as well. Also, for forward pass -> padding side will be right
        if self.tokenizer.padding_side == "left":
            input_ids = [torch.flip(_input_ids, [0]) for _input_ids in input_ids]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=batch_first,
            padding_value=padding_value)
        if self.tokenizer.padding_side == "left":
            input_ids = torch.flip(input_ids, [1])
        return input_ids

    def __call__(self, batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor]:
        indices, input_ids, images, input_ids_E, input_ids_C = zip(*batch)
        input_ids = self.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id)
        default_tokenizer_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side="right" # for forward
        input_ids_E = self.pad_sequence(
            input_ids_E,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id)
        input_ids_C = self.pad_sequence(
            input_ids_C,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id)
        self.tokenizer.padding_side = default_tokenizer_padding_side

        images = torch.stack(images, dim=0)

        # now tile each tensor on dim=0
        if self.num_generations > 1:
            input_ids   = input_ids.repeat_interleave(self.num_generations, dim=0)
            input_ids_E = input_ids_E.repeat_interleave(self.num_generations, dim=0)
            input_ids_C = input_ids_C.repeat_interleave(self.num_generations, dim=0)
            images      = images.repeat_interleave(self.num_generations, dim=0)
            # duplicate indices in Python
            indices = [i for i in indices for _ in range(self.num_generations)]

        return indices, input_ids, images, input_ids_E, input_ids_C


def create_data_loader(questions, image_folder, tokenizer, image_processor, model_config, batch_size=1, num_workers=4, num_generations=1):
    dataset = CustomDataset(questions, image_folder, tokenizer, image_processor, model_config)
    collator = DataCollatorForVisualTextGeneration(tokenizer, num_generations)
    data_loader = DataLoader(dataset, collate_fn=collator, batch_size=batch_size, num_workers=num_workers, shuffle=False)
    return data_loader


def eval_model(args):
    config.isEval, config.isTrain=True, False
    disable_torch_init()
    torch_dtype = torch.bfloat16
    device = "cuda"
    def cast_to_dtype(md):
        for module in md.modules():
            if isinstance(module, (torch.nn.LayerNorm, torch.nn.Embedding)):
                module.to(torch.bfloat16)

    ######################################################
    ## Initializing and loading steerer and steeringGate
    ######################################################

    # Load model weights for trained steerer and steering gate
    sv_model = Steerer(input_dimension=4096, hidden_dimension=512, output_dimension=4096).to("cuda") 
    steerer_weights = f"/projects/vision/anushka/steering/LLaVA-NeXT/internGroundTruth/LLaVA/llava/serve/Steerer2_0/llava_trainings/{args.save_path}/SteererWeights.pth"
    sv_model.load_state_dict(torch.load(steerer_weights, weights_only=True))
    sv_model.to("cuda", dtype=torch.bfloat16)
    cast_to_dtype(sv_model)

    sg_model = SteeringGate(input_dimension=4096, hidden_dimension=512, output_dimension=4096).to("cuda") 
    steeringGate_weights = f"/projects/vision/anushka/steering/LLaVA-NeXT/internGroundTruth/LLaVA/llava/serve/Steerer2_0/llava_trainings/{args.save_path}/SteeringGateWeights.pth"
    sg_model.load_state_dict(torch.load(steeringGate_weights, weights_only=True))
    sg_model.to("cuda", dtype=torch.bfloat16)
    cast_to_dtype(sg_model)


    # layers to hook the model on
    layer_id_list_strs = args.layer_id.split(',') if args.layer_id else list(range(0, 32, 1))
    layer_id_list = list(map(int, layer_id_list_strs))

    config.num_layers = len(layer_id_list)  # keeping track of the number of layers

    ###########################
    # intialize the llava model
    ###########################
    # Add the LLaVA directory to the Python path
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))

    model_name = get_model_name_from_path(args.model_name_or_path)
    tokenizer, llava_model, image_processor, context_len = load_pretrained_model(
        args.model_name_or_path,
        None,
        model_name,
        # args.load_8bit,
        # args.load_4bit,
        device_map=None,
        device=device,
        attn_implementation=args.attn_implementation,
    )
    tokenizer.padding_side = "left"
    llava_model.to(device, dtype=torch.bfloat16)

    print("Loaded all models separately")

    ###################
    # creating WrapperModel object
    ###################

    model = WrapperModel(llava_model, sv_model, sg_model, layer_id_list, args.file_append, lambda_amplify=args.steering_strength)
    model = model.to("cuda", dtype=torch.bfloat16)
    print("Loaded Wrapper Model")

    # tokenizer and processor
    processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
    processor.tokenizer = tokenizer
    processor.image_processor = image_processor
    print("Loaded processor")


    

    ################
    # Dataset
    ################
    questions = [json.loads(q) for q in open(args.data_path, "r")]

    data_loader = create_data_loader(
        questions,
        "", # image_folder
        tokenizer,
        image_processor,
        model.config,
        batch_size=args.batch_size,
        # batch_size=1,
        num_workers=1, # temporary
        num_generations=args.num_generations
    )


    output_file = f'/Steerer2_0/{args.file_append}.jsonl' # save path
    model.eval()
    with torch.no_grad():
        generated_outputs = []
        for indices, input_ids, image_tensor, input_ids_E, input_ids_C in tqdm(data_loader):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16) and torch.inference_mode():
                # can be optimized further, running non-optimized version of code
                config.run_type="entailment"
                model.forward(input_ids=input_ids_E.cuda(), images=image_tensor.cuda(), attention_mask=(input_ids_E != tokenizer.pad_token_id).bool().cuda())
                config.run_type="contradictory"
                model.forward(input_ids=input_ids_C.cuda(), images=image_tensor.cuda(), attention_mask=(input_ids_C != tokenizer.pad_token_id).bool().cuda())
                config.run_type="main"
                
                output_ids = model.generate(
                    input_ids.to(device='cuda', non_blocking=True),
                    images=image_tensor.to(dtype=torch.bfloat16, device='cuda', non_blocking=True),
                    do_sample=True if args.temperature > 0 else False,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=512
                )

            outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)

            with open(output_file, 'a', encoding='utf-8') as f:
                for index, output in zip(indices, outputs):
                    f.write(json.dumps(output) + '\n')
                
            
            # reset activations
            config.entailment_layer_activations = [[] for _ in range(len(layer_id_list))]
            config.contradictory_layer_activations = [[] for _ in range(len(layer_id_list))]
            config.unsteered_layer_activations = [[] for _ in range(len(layer_id_list))]
            
    
        
 
def parse_args():
    """
    Parse arguments
    """
    parser = argparse.ArgumentParser(
        description="Parse training and model configuration arguments."
    )

    # Required arguments
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="Path to pretrained model or model identifier.",
    )

    # generation sequence length
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=512,
        help="Maximum sequence length for tokenized inputs.",
    )

    parser.add_argument(
        "--attn_implementation",
        type=str,
        choices=["flash_attention", "flash_attention_2"],
        default="flash_attention_2",
        help="Attention mechanism to use.",
    )

    parser.add_argument(
        "--eval_samples",
        type=int,
        default=16,
        help="Number of samples to use for evaluation. Use None for all samples.",
    )

    parser.add_argument(
        "--save_path",
        type=str,
        required=True,
        help="Which llava_trainings file should it be saved under"
    )

    parser.add_argument(
        "--file_append",
        type=str,
        required=True,
        help="String to append the .csv file name with"
    )

    parser.add_argument(
        "--steering_strength",
        type=float,
        required=False,
        default=1.0,
        help="Steering intervention strength"
    )

    parser.add_argument(
        "--model_base",
        type=str,
        required=False,
        default=None
    )

    parser.add_argument(
        "--layer_id",
        type=str,
        required=False,
        default=None
    )

    parser.add_argument(
        "--batch_size",
        type=int, 
        default=1
    )

    
    parser.add_argument(
        "--temperature",
        type=float, 
        default=0
    )
    parser.add_argument(
        "--top_p",
        type=float, 
        default=1
    )

    parser.add_argument(
        "--num_generations",
        type=int, 
        default=1,
        help="Number of generations per sample"
    )
    parser.add_argument(
        "--num_samples",
        type=int, 
        default=-1,
        help="Number of samples"
    )

    parser.add_argument(
    "--data_path",
    type=str, 
    default="/dataset/evaluation_dataset_27_4_dedup.jsonl"
    )
    # Additional arguments can be added here if needed.
    return parser.parse_args()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    args = parse_args()

    eval_model(args)
