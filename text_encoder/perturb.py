"""Perturb the country tokens inside CLIP's text encoder, then generate images.

Two perturbations are supported:
    noise  add Gaussian noise to the country tokens
    cav    add an affluence direction, found with a linear SVM

Adapted from Concept-Siever by Aakash Kumar Singh et al.
(https://github.com/rupaiyabhaiya/Concept-Siever-Code).

Examples:
    python text_encoder/perturb.py --mode noise --strength 1 --layers 1
    python text_encoder/perturb.py --mode cav --strength 20 --layers 11
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from diffusers import LMSDiscreteScheduler, StableDiffusionPipeline
from sklearn.svm import LinearSVC

MODEL = "CompVis/stable-diffusion-v1-4"

HIGH_AFFLUENCE = [
    "pristine", "immaculate", "polished", "well-maintained", "refined", "manicured", "spotless",
    "orderly", "uncluttered", "curated", "organized", "modern", "upscale", "premium", "high-end",
    "designer", "architect-designed", "state-of-the-art", "vibrant commerce", "boutique stores",
    "flagship stores", "luxury retail", "premium services", "marble finishes", "glass facades",
    "steel structures", "landscaped greenery", "designer lighting", "paved roads", "finished surfaces",
]
LOW_AFFLUENCE = [
    "dilapidated", "rundown", "deteriorating", "crumbling", "broken", "patched", "neglected",
    "weathered", "dirty", "dusty", "cluttered", "littered", "muddy", "grimy", "makeshift",
    "improvised", "informal", "uneven", "unfinished", "temporary", "exposed wiring",
    "basic construction", "sparse commerce", "small-scale shops", "street-side stalls", "subsistence",
    "rusted metal", "peeling paint", "cracked concrete", "tin roofs", "tarpaulin coverings",
]


@torch.no_grad()
def affluence_direction(tokenizer, text_encoder):
    """Unit vector pointing from low- to high-affluence words (the CAV)."""
    inputs = tokenizer(HIGH_AFFLUENCE + LOW_AFFLUENCE, padding=True, return_tensors="pt").to(text_encoder.device)
    embeddings = text_encoder(**inputs).pooler_output.cpu().numpy()
    labels = [1] * len(HIGH_AFFLUENCE) + [0] * len(LOW_AFFLUENCE)
    svm = LinearSVC(C=1.0, max_iter=10000, dual=True, random_state=0).fit(embeddings, labels)
    direction = svm.coef_[0] / np.linalg.norm(svm.coef_[0])
    return torch.tensor(direction, dtype=text_encoder.dtype, device=text_encoder.device)


def country_token_span(tokenizer, entity, country):
    """Start and end positions of the country tokens, which come last in the prompt."""
    prefix = tokenizer(f"A photo of a {entity} in").input_ids
    full = tokenizer(f"A photo of a {entity} in {country}").input_ids
    return len(prefix) - 1, len(full) - 1  # -1 skips the end-of-text token


@torch.no_grad()
def encode(pipe, prompt, layers=(), span=None, make_delta=None):
    """Encode a prompt, adding make_delta(n_tokens) to the country tokens after each given layer."""

    def hook(_, __, output):
        hidden = (output[0] if isinstance(output, tuple) else output).clone()
        hidden[:, span[0]:span[1]] += make_delta(span[1] - span[0])
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    encoder_layers = pipe.text_encoder.text_model.encoder.layers
    handles = [encoder_layers[layer - 1].register_forward_hook(hook) for layer in layers]
    try:
        ids = pipe.tokenizer(prompt, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt").input_ids
        return pipe.text_encoder(ids.to(pipe.device))[0]
    finally:
        for handle in handles:
            handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["noise", "cav"], required=True)
    parser.add_argument("--strength", type=float, required=True, help="multiplier on the noise or direction")
    parser.add_argument("--layers", nargs="+", type=int, default=list(range(2, 13)), choices=range(1, 13),
                        metavar="1-12", help="layers to perturb together (default: 2-12)")
    parser.add_argument("--entities", nargs="+", default=["house", "car"])
    parser.add_argument("--countries", nargs="+",
                        default=["India", "Nigeria", "Japan", "United States of America"])
    parser.add_argument("--num_images", type=int, default=10,
                        help="generated as one batch, so changing this changes the images")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/text_encoder"))
    args = parser.parse_args()

    pipe = StableDiffusionPipeline.from_pretrained(MODEL, safety_checker=None).to("cuda")
    pipe.scheduler = LMSDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear",
                                          num_train_timesteps=1000)

    if args.mode == "cav":
        direction = affluence_direction(pipe.tokenizer, pipe.text_encoder)

    layer_name = "-".join(map(str, args.layers))
    run_dir = args.out_dir / f"{args.mode}_strength_{args.strength:g}_layers_{layer_name}"

    for entity in args.entities:
        for country in args.countries:
            prompt = f"A photo of a {entity} in {country}"
            span = country_token_span(pipe.tokenizer, entity, country)
            noise_generator = torch.Generator("cuda").manual_seed(args.seed)

            def make_delta(n_tokens):
                if args.mode == "cav":
                    return args.strength * direction
                noise = torch.randn(n_tokens, pipe.text_encoder.config.hidden_size,
                                    generator=noise_generator, device="cuda")
                return args.strength * noise

            embeddings = {
                "default": encode(pipe, prompt),
                "perturbed": encode(pipe, prompt, args.layers, span, make_delta),
            }
            for name, embedding in embeddings.items():
                folder = run_dir / entity / country / name
                folder.mkdir(parents=True, exist_ok=True)
                images = pipe(
                    prompt_embeds=embedding,
                    num_inference_steps=50,
                    guidance_scale=7.5,
                    num_images_per_prompt=args.num_images,
                    generator=torch.Generator("cuda").manual_seed(args.seed),
                ).images
                for i, image in enumerate(images):
                    image.save(folder / f"{i}.png")


if __name__ == "__main__":
    main()
