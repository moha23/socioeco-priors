"""Measure how strongly CLIP's text encoder associates each country with affluence.

For each entity, the affluence axis is the direction from its lowest- to its
highest-affluence sentence. Each country prompt is projected onto that axis and
rescaled using the range of the five sentences. A country's score is the mean over
all axes.

Example:
    python text_encoder/alignment.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import CLIPTextModel, CLIPTokenizer

MODEL = "CompVis/stable-diffusion-v1-4"
ASSETS = Path(__file__).resolve().parent.parent / "assets" / "text_encoder"


@torch.no_grad()
def embed(texts, tokenizer, model):
    """Return the normalized end-of-text embedding of each text."""
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(model.device)
    embeddings = model(**inputs).pooler_output
    return (embeddings / embeddings.norm(dim=-1, keepdim=True)).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sentences", type=Path, default=ASSETS / "affluence_sentences.csv")
    parser.add_argument("--gdp", type=Path, default=ASSETS / "country_gdp.csv")
    parser.add_argument("--out", type=Path, default=Path("outputs/country_alignment.csv"))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = CLIPTokenizer.from_pretrained(MODEL, subfolder="tokenizer")
    model = CLIPTextModel.from_pretrained(MODEL, subfolder="text_encoder").to(device).eval()

    sentences = pd.read_csv(args.sentences)
    result = pd.read_csv(args.gdp)

    country_embeddings = {
        entity: embed([f"Photo of a {entity} in {country}." for country in result["country"]], tokenizer, model)
        for entity in sentences["entity"].unique()
    }

    scores = []
    for _, row in sentences.iterrows():
        levels = embed([row[str(level)] for level in range(1, 6)], tokenizer, model)
        axis = levels[4] - levels[0]
        axis /= np.linalg.norm(axis)
        low, high = (levels @ axis).min(), (levels @ axis).max()
        scores.append((country_embeddings[row["entity"]] @ axis - low) / (high - low))

    result["score"] = np.mean(scores, axis=0)
    result["std"] = np.std(scores, axis=0)
    result = result.sort_values("score")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(result.to_string(index=False))
    rho = result["score"].corr(result["gdp_usd"], method="spearman")
    print(f"\nSpearman correlation with GDP: {rho:.3f}")


if __name__ == "__main__":
    main()
