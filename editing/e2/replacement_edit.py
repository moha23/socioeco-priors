"""E2: attention injection with Prompt-to-Prompt (Stable Diffusion 1.4).

Adapted from Prompt-to-Prompt by Google (https://github.com/google/prompt-to-prompt),
Copyright 2022 Google LLC, Apache License 2.0. The attention control logic is
unchanged; the model loading, image saving and experiment loop are ours.

Source and target are the reverse of Prompt-to-Prompt's naming:
    --source  country whose image is edited (prompts[1])
    --target  country whose attention maps are injected (prompts[0])

Example, run from this folder:
    python replacement_edit.py --source USA --target India
"""
import argparse
import os

from typing import Optional, Union, Tuple, Dict
import torch
from diffusers import StableDiffusionPipeline
import abc
import ptp_utils
import seq_aligner

parser = argparse.ArgumentParser()
parser.add_argument("--source", required=True, help="country whose image is edited")
parser.add_argument("--target", required=True, help="country whose attention maps are injected")
args = parser.parse_args()

LOW_RESOURCE = False
NUM_DIFFUSION_STEPS = 50
GUIDANCE_SCALE = 7.5
MAX_NUM_WORDS = 77
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
ldm_stable = StableDiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4").to(device)
tokenizer = ldm_stable.tokenizer

class AttentionControl(abc.ABC):
    
    def step_callback(self, x_t):
        return x_t
    
    def between_steps(self):
        return
    
    @property
    def num_uncond_att_layers(self):
        return self.num_att_layers if LOW_RESOURCE else 0
    
    @abc.abstractmethod
    def forward (self, attn, is_cross: bool, place_in_unet: str):
        raise NotImplementedError

    def __call__(self, attn, is_cross: bool, place_in_unet: str):
        if self.cur_att_layer >= self.num_uncond_att_layers:
            if LOW_RESOURCE:
                attn = self.forward(attn, is_cross, place_in_unet)
            else:
                h = attn.shape[0]
                attn[h // 2:] = self.forward(attn[h // 2:], is_cross, place_in_unet)
        self.cur_att_layer += 1
        if self.cur_att_layer == self.num_att_layers + self.num_uncond_att_layers:
            self.cur_att_layer = 0
            self.cur_step += 1
            self.between_steps()
        return attn
    
    def reset(self):
        self.cur_step = 0
        self.cur_att_layer = 0

    def __init__(self):
        self.cur_step = 0
        self.num_att_layers = -1
        self.cur_att_layer = 0

class EmptyControl(AttentionControl):
    
    def forward (self, attn, is_cross: bool, place_in_unet: str):
        return attn
    
    
class AttentionStore(AttentionControl):

    @staticmethod
    def get_empty_store():
        return {"down_cross": [], "mid_cross": [], "up_cross": [],
                "down_self": [],  "mid_self": [],  "up_self": []}

    def forward(self, attn, is_cross: bool, place_in_unet: str):
        key = f"{place_in_unet}_{'cross' if is_cross else 'self'}"
        if attn.shape[1] <= 32 ** 2:  # avoid memory overhead
            self.step_store[key].append(attn)
        return attn

    def between_steps(self):
        if len(self.attention_store) == 0:
            self.attention_store = self.step_store
        else:
            for key in self.attention_store:
                for i in range(len(self.attention_store[key])):
                    self.attention_store[key][i] += self.step_store[key][i]
        self.step_store = self.get_empty_store()

    def get_average_attention(self):
        average_attention = {key: [item / self.cur_step for item in self.attention_store[key]] for key in self.attention_store}
        return average_attention


    def reset(self):
        super(AttentionStore, self).reset()
        self.step_store = self.get_empty_store()
        self.attention_store = {}

    def __init__(self):
        super(AttentionStore, self).__init__()
        self.step_store = self.get_empty_store()
        self.attention_store = {}

        
class AttentionControlEdit(AttentionStore, abc.ABC):
    
    def step_callback(self, x_t):
        if self.local_blend is not None:
            x_t = self.local_blend(x_t, self.attention_store)
        return x_t
        
    def replace_self_attention(self, attn_base, att_replace):
        if att_replace.shape[2] <= 16 ** 2:
            return attn_base.unsqueeze(0).expand(att_replace.shape[0], *attn_base.shape)
        else:
            return att_replace
    
    @abc.abstractmethod
    def replace_cross_attention(self, attn_base, att_replace):
        raise NotImplementedError
    
    def forward(self, attn, is_cross: bool, place_in_unet: str):
        super(AttentionControlEdit, self).forward(attn, is_cross, place_in_unet)
        if is_cross or (self.num_self_replace[0] <= self.cur_step < self.num_self_replace[1]):
            h = attn.shape[0] // (self.batch_size)
            attn = attn.reshape(self.batch_size, h, *attn.shape[1:])
            attn_base, attn_repalce = attn[0], attn[1:]
            if is_cross:
                alpha_words = self.cross_replace_alpha[self.cur_step]
                attn_repalce_new = self.replace_cross_attention(attn_base, attn_repalce) * alpha_words + (1 - alpha_words) * attn_repalce
                attn[1:] = attn_repalce_new
            else:
                attn[1:] = self.replace_self_attention(attn_base, attn_repalce)
            attn = attn.reshape(self.batch_size * h, *attn.shape[2:])
        return attn
    
    def __init__(self, prompts, num_steps: int,
                 cross_replace_steps: Union[float, Tuple[float, float], Dict[str, Tuple[float, float]]],
                 self_replace_steps: Union[float, Tuple[float, float]],
                 local_blend: Optional[object]):
        super(AttentionControlEdit, self).__init__()
        self.batch_size = len(prompts)
        self.cross_replace_alpha = ptp_utils.get_time_words_attention_alpha(prompts, num_steps, cross_replace_steps, tokenizer).to(device)
        if type(self_replace_steps) is float:
            self_replace_steps = 0, self_replace_steps
        self.num_self_replace = int(num_steps * self_replace_steps[0]), int(num_steps * self_replace_steps[1])
        self.local_blend = local_blend

class AttentionReplace(AttentionControlEdit):

    def replace_cross_attention(self, attn_base, att_replace):
        return torch.einsum('hpw,bwn->bhpn', attn_base, self.mapper)
      
    def __init__(self, prompts, num_steps: int, cross_replace_steps: float, self_replace_steps: float,
                 local_blend: Optional[object] = None):
        super(AttentionReplace, self).__init__(prompts, num_steps, cross_replace_steps, self_replace_steps, local_blend)
        self.mapper = seq_aligner.get_replacement_mapper(prompts, tokenizer).to(device)


def run_and_display(prompts, controller, img_name, self_step, latent=None, run_baseline=False, generator=None):
    # The plain-SD pass (EmptyControl) is only needed when the baselines (org / wo_p2p) are saved.
    # Skipping it does not change the p2p result: with latent=None the controller run draws the
    # same initial noise from a freshly seeded generator.
    if run_baseline:
        images_wo_p2p, latent = ptp_utils.text2image_ldm_stable(ldm_stable, prompts, EmptyControl(), latent=latent, num_inference_steps=NUM_DIFFUSION_STEPS, guidance_scale=GUIDANCE_SCALE, generator=generator, low_resource=LOW_RESOURCE)
    else:
        images_wo_p2p = []
    images_w_p2p, x_t = ptp_utils.text2image_ldm_stable(ldm_stable, prompts, controller, latent=latent, num_inference_steps=NUM_DIFFUSION_STEPS, guidance_scale=GUIDANCE_SCALE, generator=generator, low_resource=LOW_RESOURCE)
    img_path = os.path.dirname(img_name)+"/"+os.path.basename(img_name).split(".")[0]+"_"
    # self_step == 0.0 -> save org, wo_p2p and w_p2p; anything else -> only w_p2p
    ptp_utils.save_images_sep(images_wo_p2p, images_w_p2p, img_path, 0.0 if run_baseline else self_step)
    return images_w_p2p, x_t

SEEDS = range(100)

# The country token's cross-attention is replaced for the first 40% of steps. All other
# tokens follow "default_": 1.0, so their cross-attention is replaced at every step.
CROSS_STEP = 0.4
SELF_STEPS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # edit strength s
CONCEPTS = ["house", "car", "stove", "cooking pot", "chair", "bag", "kitchen", "storefront", "backyard"]

if __name__ == "__main__":
    for concept in CONCEPTS:
        # Prompt-to-Prompt injects the attention maps of prompts[0] into the generation of prompts[1].
        prompts = [f"A photo of a {concept} in {args.target}", f"A photo of a {concept} in {args.source}"]
        for s in SELF_STEPS:
            path = f"results/{args.source}_{args.target}/{concept}/cross_{CROSS_STEP}_self_{s}"
            os.makedirs(path, exist_ok=True)
            for seed in SEEDS:
                if os.path.exists(f"{path}/seed_{seed}_w_p2p.png"):
                    continue
                g = torch.Generator(device='cuda').manual_seed(seed)
                controller = AttentionReplace(prompts, NUM_DIFFUSION_STEPS,
                                              cross_replace_steps={"default_": 1.0, args.source: CROSS_STEP},
                                              self_replace_steps=s)
                # The images without editing are the same for every s, so they are saved once.
                run_and_display(prompts, controller, img_name=f"{path}/seed_{seed}.png", self_step=-1,
                                latent=None, run_baseline=(s == SELF_STEPS[0]), generator=g)
