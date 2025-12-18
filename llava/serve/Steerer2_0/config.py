from docx import Document

entailment_layer_activations = list()
contradictory_layer_activations = list()
unsteered_layer_activations = list()
steer_activations = list()
# unsteered_again = True # remains true always except grpo train

token_index = None
accumulation_steps = 1 # holding off for now

run_type = "main" # denotes which setting or input the model.forward call is intended for. Options: (entailed, contradictory, unsteered, main)

eos_token_id = 2 # default
layer_num_mapping = {}
num_layers = 0
isEval = False # evaluation mode or not
isTrain = False # training set up or not
# this will be set in the for loop of the evaluation script
eval_first_forward = False # first forward call, to find the last token especially given padding. But every consequent call is only 1 token

# Create a new Document
gate_sum=0.0
doc = Document()

# for llava -  ideally, can take this from llava config
num_img_tokens = 576 # can extract this from the config.json file of the model. This setting is in particular for llava 
block_tokens = num_img_tokens - 1 # the -1 is from the special tokens image token and start token

step_number = 0
grad_acc = 1

mask_tokens = None

count_list = []
# count_tester = 0  # debugging?

should_steer = [True]*32 # per layer check

isGeneration=False

assistant_token_pos = []
sys_prompt_tokens = 36 # depends on the system prompt -> probably better to calculate by tokenizing values; hardcoded for now
start_tokens = 576+36-1 # image tokens + system prompt tokens - special tokens that get removed
##### note, special token at index = 35, 0:35 works for decoding
##### 0-34, i.e. 35 tokens are start token + prompt tokens
##### index 35 = image token
##### suppose there are 53 tokens, in that 0-34 (inclusive) = <s> prompt , 35: image token, 36:53 - question tokens
##### todo: calculate total -tokens when image is added

# for visualization
diff = None
no_steering = False