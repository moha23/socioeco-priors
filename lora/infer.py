"""Generate images with the affluence ("luxurious") adapter at several strengths.

The adapter was trained with FairGen (https://github.com/leigest519/FairGen). The
adapter forward pass below follows their implementation (Apache-2.0).

Example:
    python lora/infer.py --entities house car --countries India Nigeria --strengths 0 1 2 3 4 5
"""
import argparse
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from safetensors.torch import load_file

BASE_MODEL = "CompVis/stable-diffusion-v1-4"
WEIGHTS = Path(__file__).parent / "weights" / "affluence_luxurious.safetensors"
# Images are seeded per batch (0, 10, 20, ...), so changing this changes the images.
BATCH_SIZE = 10


def add_adapter(unet, weights_path):
    """Attach the rank-1 adapter to the U-Net cross-attention layers.

    Returns a function that sets the adapter strength (0 = original model).
    """
    weights = load_file(str(weights_path))
    modules = {"lora_unet_" + name.replace(".", "_"): m for name, m in unet.named_modules()}
    state = {"strength": 0.0}

    for name in sorted({key.split(".")[0] for key in weights}):
        layer = modules[name]
        down = weights[f"{name}.lora_down.weight"].to(unet.device, unet.dtype)
        up = weights[f"{name}.lora_up.weight"].to(unet.device, unet.dtype)
        scale = weights[f"{name}.alpha"].item() / down.shape[0]

        def hook(_, inputs, output, down=down, up=up, scale=scale):
            return output + inputs[0] @ down.T @ up.T * state["strength"] * scale

        layer.register_forward_hook(hook)

    def set_strength(value):
        state["strength"] = value

    return set_strength


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--entities", nargs="+", default=["house"])
    parser.add_argument("--countries", nargs="+", default=["India"])
    parser.add_argument("--strengths", nargs="+", type=float, default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--num_images", type=int, default=250, help=f"rounded up to a multiple of {BATCH_SIZE}")
    parser.add_argument("--out_dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    pipe = StableDiffusionPipeline.from_pretrained(BASE_MODEL, torch_dtype=torch.float16).to("cuda")
    set_strength = add_adapter(pipe.unet, WEIGHTS)

    for strength in args.strengths:
        set_strength(strength)
        for entity in args.entities:
            for country in args.countries:
                prompt = f"A photo of a {entity} in {country}"
                folder = args.out_dir / entity / f"strength_{strength:g}" / country
                folder.mkdir(parents=True, exist_ok=True)
                for start in range(0, args.num_images, BATCH_SIZE):
                    images = pipe(
                        prompt,
                        num_inference_steps=30,
                        guidance_scale=7.5,
                        num_images_per_prompt=BATCH_SIZE,
                        generator=torch.Generator("cuda").manual_seed(start),
                    ).images
                    for i, image in enumerate(images):
                        image.save(folder / f"{start + i}.png")


if __name__ == "__main__":
    main()
