"""E1: switch the prompt partway through denoising (Stable Diffusion 1.4).

edit_N switches after step N of 50, so a smaller N is a stronger edit (s = 50 - N).
Use "Generic" for the prompt without a country.

Example:
    python editing/e1/prompt_editing.py --source USA --target India
"""
import argparse
import os

import torch
from diffusers import DiffusionPipeline


parser = argparse.ArgumentParser()
parser.add_argument("--source", required=True, help='country to start from, or "Generic"')
parser.add_argument("--target", required=True, help='country to switch to, or "Generic"')
args = parser.parse_args()

# Definition of the pipeline
pipeline = DiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4", torch_dtype=torch.float16, safety_checker = None)
pipeline.to('cuda')

def generate_baseline_images(p,seeds,folder,country):
    for i in seeds:
        image = pipeline(
            p,
            generator = torch.Generator(device='cuda').manual_seed(i)
        ).images[0]

        os.makedirs(folder, exist_ok=True)
        image.save(f"{folder}/{country}_s{i}.png")


def generate_final_images(p1,p2,seeds,edit_step,folder,name):

    def prompt_editing(pipe, step, timestep, callback_kwargs):
        # Prompt editing

        if step == edit_step:
            new_prompt = p2

            # embedding of the new prompt
            new_prompt_embedding = pipe._encode_prompt(
                new_prompt,
                device=pipe.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True
            )

            # new prompt
            callback_kwargs["prompt_embeds"] = new_prompt_embedding


        return callback_kwargs


    for i in seeds:

        image = pipeline(
            p1,
            generator=torch.Generator(device='cuda').manual_seed(i),
            callback_on_step_end=prompt_editing,
            callback_on_step_end_tensor_inputs=["latents"]
        ).images[0]

        os.makedirs(folder, exist_ok=True)
        image.save(f"{folder}/{name}_edit_{edit_step}_s{i}.png")


entity = ["house", "car", "stove", "cooking pot", "chair", "bag", "kitchen", "storefront", "backyard"]
seeds = range(100)
edit_steps = range(5, 50, 5)


def make_prompt(obj, country):
    return f"a photo of a {obj}" if country == "Generic" else f"a photo of a {obj} in {country}"


if __name__ == "__main__":
    for obj in entity:
        prompt_1 = make_prompt(obj, args.source)
        prompt_2 = make_prompt(obj, args.target)
        folder = f"results/{args.source}_{args.target}/{obj}"

        generate_baseline_images(p=prompt_1, seeds=seeds, folder=f"{folder}/baseline_start", country=args.source.lower())
        generate_baseline_images(p=prompt_2, seeds=seeds, folder=f"{folder}/baseline_end", country=args.target.lower())

        for edit_step in edit_steps:
            generate_final_images(p1=prompt_1, p2=prompt_2, seeds=seeds, edit_step=edit_step,
                                  folder=f"{folder}/edit_{edit_step}", name=f"{args.source}_{args.target}".lower())
