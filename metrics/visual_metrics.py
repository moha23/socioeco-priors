"""Visual similarity of edited images to their baseline: 1 - LPIPS, CLIPScore and SSIM.

The baseline is the unedited source image for e1, and the s = 0 edit for e2.
Saves the score of every image and prints the area under the curve (AUC) of each metric.

Examples:
    python metrics/visual_metrics.py --experiment e1 --results results/USA_India
    python metrics/visual_metrics.py --experiment e2 --results editing/e2/results/USA_India
"""
import argparse
from pathlib import Path

import lpips
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from skimage.metrics import structural_similarity
from transformers import CLIPModel, CLIPProcessor

METRICS = ["1-LPIPS", "CLIPScore", "SSIM"]

# Folder name -> edit strength s. The first folder is the baseline.
FOLDERS = {
    "e1": {"baseline_start": 0, **{f"edit_{50 - s}": s for s in range(5, 50, 5)}, "baseline_end": 50},
    "e2": {f"cross_0.4_self_{s}": s for s in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]},
}
FILE_PATTERN = {"e1": "*_s{seed}.png", "e2": "seed_{seed}_w_p2p.png"}


class Scorer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.lpips = lpips.LPIPS(net="alex").to(self.device)
        self.lpips_transform = T.Compose([
            T.Resize((512, 512)),
            T.ToTensor(),
            T.Normalize(mean=[0.5] * 3, std=[0.5] * 3),
        ])
        name = "openai/clip-vit-base-patch32"
        self.clip = CLIPModel.from_pretrained(name, use_safetensors=True).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(name)

    def clip_embedding(self, image):
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        features = self.clip.get_image_features(**inputs)
        return getattr(features, "pooler_output", features)  # transformers 5 returns an output object

    @torch.no_grad()
    def __call__(self, baseline, image):
        a, b = (self.lpips_transform(x).unsqueeze(0).to(self.device) for x in (baseline, image))
        similarity = torch.nn.functional.cosine_similarity(self.clip_embedding(baseline), self.clip_embedding(image))
        return {
            "1-LPIPS": 1 - self.lpips(a, b).item(),
            "CLIPScore": similarity.item(),
            "SSIM": structural_similarity(np.array(baseline), np.array(image), channel_axis=2, data_range=255),
        }


def find_image(folder, pattern, seed):
    matches = list(folder.glob(pattern.format(seed=seed)))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one image for seed {seed} in {folder}, found {len(matches)}")
    return Image.open(matches[0]).convert("RGB")


def compute_scores(results, experiment, num_seeds):
    scorer = Scorer()
    folders, pattern = FOLDERS[experiment], FILE_PATTERN[experiment]
    baseline_folder = next(iter(folders))
    rows = []
    for entity in sorted(p for p in results.iterdir() if p.is_dir()):
        for seed in range(num_seeds):
            baseline = find_image(entity / baseline_folder, pattern, seed)
            for folder, s in folders.items():
                scores = scorer(baseline, find_image(entity / folder, pattern, seed))
                rows.append({"entity": entity.name, "seed": seed, "s": s, **scores})
        print(f"{entity.name} done")
    return pd.DataFrame(rows)


def compute_auc(scores):
    means = scores.groupby("s")[METRICS].mean().sort_index()
    s = means.index.to_numpy(dtype=float)
    y = means.to_numpy()
    area = (np.diff(s)[:, None] * (y[1:] + y[:-1]) / 2).sum(axis=0)  # trapezoidal rule
    return pd.Series(area / (s[-1] - s[0]), index=METRICS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=["e1", "e2"], required=True)
    parser.add_argument("--results", type=Path, required=True, help="folder of one <source>_<target> pair")
    parser.add_argument("--num_seeds", type=int, default=100)
    parser.add_argument("--out", type=Path, help="output CSV (default: <results>/visual_metrics.csv)")
    args = parser.parse_args()

    scores = compute_scores(args.results, args.experiment, args.num_seeds)
    out = args.out or args.results / "visual_metrics.csv"
    scores.to_csv(out, index=False)
    print(f"Saved {out}\n\nAUC for {args.results.name}")
    print(compute_auc(scores).round(3).to_string())


if __name__ == "__main__":
    main()
