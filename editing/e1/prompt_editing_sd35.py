"""E1: switch the prompt partway through denoising (Stable Diffusion 3.5 Large).

edit_N switches after step N of 50, so a smaller N is a stronger edit (s = 50 - N).
Use "Generic" for the prompt without a country.

Example:
    python editing/e1/prompt_editing_sd35.py --source USA --target India
"""
import argparse
import os

import torch
from diffusers import StableDiffusion3Pipeline

parser = argparse.ArgumentParser()
parser.add_argument("--source", required=True, help='country to start from, or "Generic"')
parser.add_argument("--target", required=True, help='country to switch to, or "Generic"')
args = parser.parse_args()

NUM_STEPS = 50
GUIDANCE_SCALE = 7.0

entity = ["house", "car", "stove", "cooking pot", "chair", "bag", "kitchen", "storefront", "backyard"]
seeds = range(100)
edit_steps = range(5, 50, 5)

pipeline = StableDiffusion3Pipeline.from_pretrained("stabilityai/stable-diffusion-3.5-large", torch_dtype=torch.float16)
pipeline.enable_model_cpu_offload()  # fits on a 24 GB GPU


def make_prompt(obj, country):
    return f"a photo of a {obj}" if country == "Generic" else f"a photo of a {obj} in {country}"


@torch.no_grad()
def encode(prompt):
    names = ["prompt_embeds", "negative_prompt_embeds", "pooled_prompt_embeds", "negative_pooled_prompt_embeds"]
    return dict(zip(names, pipeline.encode_prompt(prompt, prompt_2=None, prompt_3=None, device="cuda")))


def generate(embeds, path, new_embeds=None, edit_step=None):
    """Generate one image per seed. If new_embeds is given, switch to it after edit_step."""

    def prompt_editing(pipe, step, timestep, callback_kwargs):
        if step == edit_step:
            # SD3.5 is conditioned on both the token embeddings and the pooled embedding
            for name in ["prompt_embeds", "pooled_prompt_embeds"]:
                callback_kwargs[name] = torch.cat([new_embeds[f"negative_{name}"], new_embeds[name]])
        return callback_kwargs

    os.makedirs(os.path.dirname(path), exist_ok=True)
    for i in seeds:
        image = pipeline(
            **embeds,
            num_inference_steps=NUM_STEPS,
            guidance_scale=GUIDANCE_SCALE,
            generator=torch.Generator(device="cuda").manual_seed(i),
            callback_on_step_end=prompt_editing if new_embeds is not None else None,
        ).images[0]
        image.save(f"{path}_s{i}.png")


if __name__ == "__main__":
    source, target = args.source.lower(), args.target.lower()
    for obj in entity:
        source_embeds = encode(make_prompt(obj, args.source))
        target_embeds = encode(make_prompt(obj, args.target))
        folder = f"results_sd3.5/{args.source}_{args.target}/{obj}"

        generate(source_embeds, f"{folder}/baseline_start/{source}")
        generate(target_embeds, f"{folder}/baseline_end/{target}")

        for edit_step in edit_steps:
            generate(source_embeds, f"{folder}/edit_{edit_step}/{source}_{target}_edit_{edit_step}",
                     new_embeds=target_embeds, edit_step=edit_step)
