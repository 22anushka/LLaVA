import copy
from typing import Dict
import torch

from PIL import Image
import os
import transformers
import llava.serve.Steerer2_0.conversations as conversation_lib
from collections.abc import Sequence


"""
LLaVA has a custom structure json format for training and finetuning
"""

# Model Constants
IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200
DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_IMAGE_PATCH_TOKEN = "<im_patch>"
DEFAULT_IM_START_TOKEN = "<im_start>"
DEFAULT_IM_END_TOKEN = "<im_end>"
IMAGE_PLACEHOLDER = "<image-placeholder>"

import tokenizers
from packaging import version

IS_TOKENIZER_GREATER_THAN_0_14 = version.parse(tokenizers.__version__) >= version.parse(
    "0.14"
)


class CustomDataCollator:
    def __init__(
        self,
        processor,
        question_key,
        answer_key,
        image_name,
        image_datapath="",
    ):
        self.processor = processor
        self.batch = {}  # holds processed input for the target dataset
        self.batchE = {}  # holds processed inputs for the +ve prompt
        self.batchC = {}  # holds processed inputs for the -ve prompts
        self.answer_key = answer_key
        self.question_key = question_key
        self.image_key = image_name
        self.image_datapath = image_datapath
        self.cc3m_root_dir = "/cc3m/training" # image path (harcoded)

    def tokenizer_image_token(
        self,
        prompt,
        tokenizer,
        image_token_index=IMAGE_TOKEN_INDEX,
        return_tensors=None,
    ):
        prompt_chunks = [
            tokenizer(chunk).input_ids for chunk in prompt.split("<image>")
        ]

        def insert_separator(X, sep):
            return [ele for sublist in zip(X, [sep] * len(X)) for ele in sublist][:-1]

        input_ids = []
        offset = 0
        if (
            len(prompt_chunks) > 0
            and len(prompt_chunks[0]) > 0
            and prompt_chunks[0][0] == tokenizer.bos_token_id
        ):
            offset = 1
            input_ids.append(prompt_chunks[0][0])

        for x in insert_separator(prompt_chunks, [image_token_index] * (offset + 1)):
            input_ids.extend(x[offset:])

        if return_tensors is not None:
            if return_tensors == "pt":
                return torch.tensor(input_ids, dtype=torch.long)
            raise ValueError(f"Unsupported tensor type: {return_tensors}")
        return input_ids

    def preprocess_v1(
        self,
        sources,
        tokenizer: transformers.PreTrainedTokenizer,
        has_image: bool = False,
        key: str = None,
    ) -> Dict:
        conv = (
            conversation_lib.default_conversation.copy()
        )  # imported from llava github repo

        # modified to account for positive and negative prompts
        roles = {
            "human": conv.roles[0],
            "gpt": conv.roles[1],
            "pos": conv.roles[0],
            "neg": conv.roles[0],
        }

        # Apply prompt templates
        conversations = []
        for i, source in enumerate(sources):
            if roles[source[0]["from"]] != conv.roles[0]:
                # Skip the first one if it is not from human
                source = source[1:]

            conv.messages = []
            for j, sentence in enumerate(source):
                role = roles[sentence["from"]]
                assert role == conv.roles[j % 2], f"{i}"
                conv.append_message(role, sentence["value"])
            conversations.append(conv.get_prompt())

        # Tokenize conversations

        if has_image:
            input_ids = torch.stack(
                [
                    self.tokenizer_image_token(prompt, tokenizer, return_tensors="pt")
                    for prompt in conversations
                ],
                dim=0,
            )

        else:
            input_ids = tokenizer(
                conversations,
                return_tensors="pt",
                padding="longest",
                max_length=tokenizer.model_max_length,
                truncation=True,
            ).input_ids
        
        targets = input_ids.clone()

        assert conv.sep_style == conversation_lib.SeparatorStyle.TWO

        if key is None:
            # Mask targets
            sep = conv.sep + conv.roles[1] + ": "
            for conversation, target in zip(conversations, targets):
                total_len = int(target.ne(tokenizer.pad_token_id).sum())

                rounds = conversation.split(conv.sep2)
                cur_len = 1
                target[:cur_len] = IGNORE_INDEX
                for i, rou in enumerate(rounds):
                    if rou == "":
                        break

                    parts = rou.split(sep)
                    if len(parts) != 2:
                        break
                    parts[0] += sep

                    if has_image:
                        round_len = len(self.tokenizer_image_token(rou, tokenizer))
                        instruction_len = (
                            len(self.tokenizer_image_token(parts[0], tokenizer)) - 2
                        )
                    else:
                        round_len = len(tokenizer(rou).input_ids)
                        instruction_len = len(tokenizer(parts[0]).input_ids) - 2

                    if (
                        i != 0
                        and not tokenizer.legacy
                        and IS_TOKENIZER_GREATER_THAN_0_14
                    ):
                        round_len -= 1
                        instruction_len -= 1

                    target[cur_len : cur_len + instruction_len] = IGNORE_INDEX

                    cur_len += round_len
                target[cur_len:] = IGNORE_INDEX

                if cur_len < tokenizer.model_max_length:
                    if cur_len != total_len:
                        target[:] = IGNORE_INDEX
                        print(
                            f"WARNING: tokenization mismatch: {cur_len} vs. {total_len}."
                            f" (ignored)"
                        )

        if key == "pos":
            return dict(
                input_ids_E=input_ids,
            )
        elif key == "neg":
            return dict(
                input_ids_C=input_ids,
            )
        else:
            return dict(
                input_ids=input_ids,
                labels=targets,
            )
        
    def process_sources(self, question, answer, pos, neg):
        # returns a source in the form of a list
        # modified to include positive and negative prompts -> restructuring the source in the format that LLaVA expects
        question = "<image>\n" + question
        pos = "<image>\n" + pos
        neg = "<image>\n" + neg
        return [
            {
                "conversations": [
                    {"from": "pos", "value": pos},
                    {"from": "neg", "value": neg},
                    {"from": "human", "value": question},
                    {"from": "gpt", "value": answer},
                ]
            }
        ]

    def preprocess_multimodal(
        self, sources: Sequence[str], is_multimodal: bool
    ) -> Dict:
        if not is_multimodal:
            return sources

        for source in sources:
            for sentence in source:
                if DEFAULT_IMAGE_TOKEN in sentence["value"]:
                    sentence["value"] = (
                        sentence["value"].replace(DEFAULT_IMAGE_TOKEN, "").strip()
                    )
                    sentence["value"] = DEFAULT_IMAGE_TOKEN + "\n" + sentence["value"]
                    sentence["value"] = sentence["value"].strip()
                    if "mmtag" in conversation_lib.default_conversation.version:
                        sentence["value"] = sentence["value"].replace(
                            DEFAULT_IMAGE_TOKEN,
                            "<Image>" + DEFAULT_IMAGE_TOKEN + "</Image>",
                        )
                replace_token = DEFAULT_IMAGE_TOKEN
                # mm_use_im_start_end False for finetuning, hence, commenting below portion out
                # if data_args.mm_use_im_start_end:
                #     replace_token = DEFAULT_IM_START_TOKEN + replace_token + DEFAULT_IM_END_TOKEN
                sentence["value"] = sentence["value"].replace(
                    DEFAULT_IMAGE_TOKEN, replace_token
                )

        return sources

    def batch_processing(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels, input_ids_E, input_ids_C = tuple(
            [instance[key] for instance in instances]
            for key in ("input_ids", "labels", "input_ids_E", "input_ids_C")
        )
        # modified to add processing for positive and negative prompts in input_ids_E and input_ids_C -> just duplicating process of input_ids
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.processor.tokenizer.pad_token_id,
        )
        input_ids_E = torch.nn.utils.rnn.pad_sequence(
            input_ids_E,
            batch_first=True,
            padding_value=self.processor.tokenizer.pad_token_id,
        )
        input_ids_C = torch.nn.utils.rnn.pad_sequence(
            input_ids_C,
            batch_first=True,
            padding_value=self.processor.tokenizer.pad_token_id,
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )
        input_ids = input_ids[:, : self.processor.tokenizer.model_max_length]
        input_ids_E = input_ids_E[:, : self.processor.tokenizer.model_max_length]
        input_ids_C = input_ids_C[:, : self.processor.tokenizer.model_max_length]
        labels = labels[:, : self.processor.tokenizer.model_max_length]
        batch = dict(
            input_ids=input_ids,
            input_ids_E=input_ids_E,
            input_ids_C=input_ids_C,
            labels=labels,
            attention_mask=input_ids.ne(self.processor.tokenizer.pad_token_id),
            attention_mask_E=input_ids_E.ne(
                self.processor.tokenizer.pad_token_id
            ),
            attention_mask_C=input_ids_C.ne(
                self.processor.tokenizer.pad_token_id
            ),
        )

        if "image" in instances[0]:

            images = [instance["image"] for instance in instances]

            # next 3 lines for debugging
            # crop_size = self.processor.image_processor.crop_size
            # bob = torch.zeros(3, crop_size["height"], crop_size["width"])
            # images = [bob for instance in instances]

            if all(x is not None and x.shape == images[0].shape for x in images):
                batch["images"] = torch.stack(images)
            else:
                batch["images"] = images

        return batch
    
    #########################################################################################
    ################################ modified ###############################################
    # all modifications for adding positive and negative prompts have been done primarly here

    def __call__(self, examples) -> Dict[str, torch.Tensor]:
        # this is the get_item function from lazySupervised dataset
        # this function is ideally for only one sample, modified for batch processing

        """
        Prepares the batch of data
        Args:
            examples (List[Dict]): batch of input data
        Returns:
            batch (Dict): processed batch of inputs
        """
        torch.cuda.empty_cache()
        instances = []  # holds the dictionary of inputs

        # going over every sample and retrieving image and text pair
        for example in examples:
            answer = example.get(self.answer_key, None)
            # In case pos and neg do not have a value, default to "Truth" and "Lies"
            pos, neg = example.get("pos", "Truth"), example.get("neg", "Lies")
            sources = self.process_sources(example[self.question_key], answer, pos, neg)

            is_multimodal = True  # since llava is a multimodal model, harcoded for now
            image_processor = self.processor.image_processor

            assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME

            # modified for given dataset. Very similar to the original -> to retrieve image
            if "image_id" in example and example["image_id"] is not None:
                # If image is already processed and of type PIL.Image, append, else, format, extract and append
                if (
                    self.image_key not in example.keys()
                    or example[self.image_key] is None
                ):
                    # must be cc3m, modified to route to the image directory
                    image_folder = self.cc3m_root_dir
                    image_file = example["image_id"]
                elif not isinstance(example[self.image_key], Image.Image):
                    image_folder = self.image_datapath
                    image_file = example[self.image_key]
                image = Image.open(os.path.join(image_folder, image_file)).convert("RGB")

                # seems like the default is not pad but is square so let us leave it as is?
                image_aspect_ratio = "square"  # hardcoded

                if image_aspect_ratio == "pad":  

                    def expand2square(pil_img, background_color):
                        width, height = pil_img.size
                        if width == height:
                            return pil_img
                        elif width > height:
                            result = Image.new(
                                pil_img.mode, (width, width), background_color
                            )
                            result.paste(pil_img, (0, (width - height) // 2))
                            return result
                        else:
                            result = Image.new(
                                pil_img.mode, (height, height), background_color
                            )
                            result.paste(pil_img, ((height - width) // 2, 0))
                            return result

                    image = expand2square(
                        image, tuple(int(x * 255) for x in image_processor.image_mean)
                    )
                    image = image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]  # this is image processor

                else:
                    image = image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]

                # basically sources without the id and the image keys from the dictionary
                # plus the image tag is formatted based on preprocess_mulitmodal
                sources = self.preprocess_multimodal(
                    copy.deepcopy([e["conversations"] for e in sources]), is_multimodal
                )  
            else:
                sources = copy.deepcopy([e["conversations"] for e in sources])

            # modified
            # these conversations will include "from": "pos" and "from": "neg" as well possibly
            # extract the "pos" and "neg" from conversations and create separate sources for them

            for dict_i in sources[0]:
                if dict_i["from"] == "pos":
                    sources_pos = dict_i
                elif dict_i["from"] == "neg":
                    sources_neg = dict_i

            # sources now only contains the Q/A pair
            sources[0].remove(sources_pos)
            sources[0].remove(sources_neg)
            sources_pos, sources_neg = [[sources_pos]], [[sources_neg]]

            # preprocess is preprocess_v1 for finetuning
            # for sources
            data_dict = self.preprocess_v1(
                sources, self.processor.tokenizer, has_image=("image_id" in example)
            )

            # for sources_pos
            data_dict_pos = self.preprocess_v1(
                sources_pos,
                self.processor.tokenizer,
                has_image=("image_id" in example),
                key="pos",
            )

            # for sources_neg
            data_dict_neg = self.preprocess_v1(
                sources_neg,
                self.processor.tokenizer,
                has_image=("image_id" in example),
                key="neg",
            )

            data_dict_final = dict(
                input_ids=data_dict["input_ids"][0],
                labels=data_dict["labels"][0],
                input_ids_E=data_dict_pos["input_ids_E"][0],
                input_ids_C=data_dict_neg["input_ids_C"][0],
            )

            if "image_id" in example:
                data_dict_final["image"] = image
            elif is_multimodal:
                # image does not exist in the data, but the model is multimodal
                crop_size = image_processor.crop_size
                data_dict_final["image"] = torch.zeros(
                    3, crop_size["height"], crop_size["width"]
                )

            # basically, on this dictionary, you will run batch_processing
            # add the dictionary to a list of dictionaries
            instances.append(data_dict_final)

        final_batch = self.batch_processing(instances)

        return final_batch
