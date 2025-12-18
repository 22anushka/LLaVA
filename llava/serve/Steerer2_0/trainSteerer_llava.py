# Always keep the global batch size the same: per_device_train_batch_size x gradient_accumulation_steps x num_gpus
# for global batch size 128, per_train_device_batch_size=8, gradient_accumulation_steps=16

import os
import sys
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["WANDB_DISABLED"] = "false"
local_rank = os.getenv("LOCAL_RANK")
from accelerate import PartialState
device_string = PartialState().process_index
import torch
import torch.nn.functional as F

# Monkey patching works globally
# Moneky-patching first before other commands
import transformers.loss.loss_utils as loss_utils

from llava.mm_utils import get_model_name_from_path
from llava.model.builder import load_pretrained_model


def custom_fixed_cross_entropy(source, target, num_items_in_batch=None, ignore_index=-100, **kwargs):
    if config.isEval:
        loss = F.cross_entropy(
            source, target, ignore_index=ignore_index, reduction="mean"
            )
        return loss
    # get all token loss
    ######################
    loss_per_token = F.cross_entropy(
        source, target, ignore_index=ignore_index, reduction="none"
    )
    return loss_per_token

# Replace the original function
loss_utils.fixed_cross_entropy = custom_fixed_cross_entropy

from datasets import load_dataset
from tqdm import tqdm
import argparse
from transformers import AutoProcessor

from transformers import TrainingArguments
from transformers import BitsAndBytesConfig

##################################################################################
# all the llava self-defined modules
import llava.serve.Steerer2_0.config as config
from llava.serve.Steerer2_0.CustomTrainer_llava import CustomTrainer
from llava.serve.Steerer2_0.CustomCallback import CustomCallback
from llava.serve.Steerer2_0.CustomDataCollator_llava import CustomDataCollator

from llava.serve.Steerer2_0.WrapperModel_llava import WrapperModel
from llava.serve.Steerer2_0.Steerer_llava_dim_2 import Steerer, SteeringGate

tqdm.pandas()
torch.autograd.set_detect_anomaly(True)

def parse_args():
    """
    Parse configurations
    """
    parser = argparse.ArgumentParser(
        description="Parse training and model configuration arguments."
    )

    # Required arguments
    parser.add_argument(
        "--dataset_name", type=str, required=True, help="Name or path of the dataset."
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        required=True,
        help="Path to pretrained model or model identifier.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory to save model checkpoints and logs.",
    )

    # Training arguments
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=8,
        help="Batch size per device during training.",
    )
    parser.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=8,
        help="Batch size per device during evaluation.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of gradient accumulation steps.",
    )
    parser.add_argument(
        "--num_train_epochs", type=int, default=3, help="Number of training epochs."
    )
    parser.add_argument(
        "--logging_steps", type=int, default=1, help="Number of steps between logging."
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to save memory.",
    )
    parser.add_argument(
        "--remove_unused_columns",
        type=lambda x: x.lower() == "true",
        default=True,
        help="Whether to remove unused columns in dataset.",
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        choices=["bfloat16", "float16", "float32"],
        help="Torch data type for model parameters.",
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=128,
        help="Maximum sequence length for tokenized inputs.",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="none",
        help="Integration to report training results (e.g., wandb, none).",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        choices=["flash_attention", "flash_attention_2"],
        default="flash_attention_2",
        help="Attention mechanism to use.",
    )
    parser.add_argument("--bf16", action="store_true", help="Use bf16 precision.")
    parser.add_argument(
        "--train_samples",
        type=int,
        default=0,
        help="Number of samples to use for training. Use None for all samples.",
    )

    # Can be removed
    parser.add_argument(
        "--start_range", type=int, default=0, help="Start index for training samples."
    )
    parser.add_argument(
        "--eval_samples",
        type=int,
        default=2,
        help="Number of samples to use for evaluation. Use None for all samples.",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="laerning rate for the steerer and steeringGate"
    )

    parser.add_argument(
        "--file_append",
        type=str,
        required=True,
        help="String to append the .csv file name with"
    )

    parser.add_argument(
        "--layer_id",
        type=str,
        required=False,
        default=None,
        help="Comma separated list of the layer ids. Default is all layers"
    )

    parser.add_argument(
        "--steerer_path",
        type=str,
        required=False,
        help="String - filename under model_init for the steerer"
    )

    parser.add_argument(
        "--steeringG_path",
        type=str,
        required=False,
        help="String - filename under model_init for the steering gate"
    )

    parser.add_argument(
        "--hidden_dim_s",
        type=int,
        required=False,
        default=512,
        help="Hidden dimension of steerer"
    )

    parser.add_argument(
        "--hidden_dim_sg",
        type=int,
        required=False,
        default=512,
        help="Hidden dimension of steering gate"
    )

    # Additional arguments can be added here if needed.
    return parser.parse_args()


if __name__ == "__main__":

    # Parse arguments
    args = parse_args()

    # Use parsed arguments for TrainingArguments and other configurations
    training_args = TrainingArguments(
        output_dir=args.output_dir+f"_{args.file_append}",
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        logging_dir=args.output_dir,  # Assuming the same as output_dir
        logging_steps=args.logging_steps,
        logging_strategy="steps",  # Log metrics at regular steps
        gradient_checkpointing=args.gradient_checkpointing,
        remove_unused_columns=args.remove_unused_columns,
        report_to=args.report_to,
        gradient_checkpointing_kwargs=dict(use_reentrant=False),
        lr_scheduler_type="cosine", # based on llava finetune.sh
        log_level="info",
        bf16=args.bf16, # by default though, if the model / hardware supports it, it will be utilized
        learning_rate=args.lr, 
        weight_decay=0, # based on finetune_lora.sh 
        warmup_ratio=0.03, # based on finetune_lora.sh, 0.03
        save_steps=100, 
        ignore_data_skip=False,  # this is to continue training from last checkpoint, etc.
        dataloader_num_workers=1,
        save_total_limit=3,
        save_strategy="steps",
        eval_strategy="steps",
        eval_steps=50,
        load_best_model_at_end=True,
    )

    # calculated for logging custom loss metrics
    config.accumulation_steps = args.gradient_accumulation_steps * args.per_device_train_batch_size
    config.grad_acc = args.gradient_accumulation_steps 
    config.isTrain=True # training mode

    # Model configuration (dictionary for flexibility)
    model_config = {
        "max_seq_length": args.max_seq_length,
        "attn_implementation": args.attn_implementation,
        "bf16": args.bf16,
    }

    torch_dtype = (
        args.torch_dtype
        if args.torch_dtype in ["auto", None]
        else getattr(torch, args.torch_dtype)
    )

    device = "cuda"

    # to ensure consistency in types
    def cast_to_dtype(md):
        for module in md.modules():
            if isinstance(module, (torch.nn.LayerNorm, torch.nn.Embedding)):
                module.to(torch.bfloat16)

    ##########################################################################
    # Steerer and SteeringGate intializations
    ##########################################################################
    # Steerer and SteeringGate init values can be found at .../Steerer2_0/model_init
    # random / default init if no path provided

    # Steerer
    sv_model = Steerer(
        input_dimension=4096, hidden_dimension=args.hidden_dim_s, output_dimension=4096
    ) 

    # steerer model init weights
    if args.steerer_path:
        steerer_weights = f"/Steerer2_0/model_init/{args.steerer_path}.pth" # ensure full path
        sv_model.load_state_dict(torch.load(steerer_weights, weights_only=True))
    sv_model.to(device, dtype=torch.bfloat16)
    cast_to_dtype(sv_model)

    #SteeringGate
    sg_model = SteeringGate(
        input_dimension=4096, hidden_dimension=args.hidden_dim_sg, output_dimension=4096
    )

    if args.steeringG_path:
        steeringGate_weights = f"/Steerer2_0/model_init/{args.steeringG_path}.pth" # ensure full path
        sg_model.load_state_dict(torch.load(steeringGate_weights, weights_only=True))
    sg_model.to("cuda", dtype=torch.bfloat16)
    cast_to_dtype(sg_model)


    ##############################################################
    # Model, Tokenizer & Processor
    ##############################################################
    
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
    llava_model.to(device, dtype=torch.bfloat16)

    print("Loaded all models separately")

    ###################
    # creating WrapperModel object
    ###################

    model = WrapperModel(llava_model, sv_model, sg_model, layer_id_list, args.file_append, lambda_amplify=1)
    model = model.to("cuda", dtype=torch.bfloat16)
    print("Loaded Wrapper Model")

    # tokenizer and processor
    processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
    processor.tokenizer = tokenizer
    processor.image_processor = image_processor
    print("Loaded processor")

    ################
    # Create a data collator to encode text and image pairs
    ################

    # predetermined in this case
    conv_mode = "llava_v1"

    ################
    # Dataset
    ################

    # create train dataset
    raw_datasets = load_dataset(
        "json",
        data_files="/dataset/train_8_4.jsonl"
        # field="mapped_data",
    )["train"]

    val_dataset = load_dataset(
        "json",
        data_files="/dataset/eval_8_4.jsonl"
        # field="mapped_data",
    )["train"]

    # data collator
    data_collator = CustomDataCollator(
        processor,
        question_key="task",
        answer_key="answer",
        image_name="img_path",
        image_datapath="", # path to images if not same as default
    )

    # define number of train and eval samples
    train_samples = args.train_samples if args.train_samples != 0 else raw_datasets._info.splits['train'].num_examples # reduced
    eval_samples = args.eval_samples
    train_dataset = raw_datasets.select(list(range(0, train_samples)))
    eval_dataset = val_dataset.select(list(range(0, eval_samples))) 

    print("TRAINING START")

    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        torch.cuda.empty_cache()
        trainer = CustomTrainer(
            learning_rate=args.lr,
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=processor.tokenizer,
            callbacks=[CustomCallback],
            data_collator=data_collator,
        )
    # start training
    # can continue training from checkpoint if required by providing checkpoint path as arg to .train()
    trainer.train()

        
    print("train complete, saving model")
    trainer.save_model(training_args.output_dir)
    print("DONE")
    sys.exit(0)