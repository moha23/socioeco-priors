# On Persistent Socioeconomic Priors in Text-to-Image Models (AAAI 2027)

[Mohana Singh*](https://github.com/moha23), [Abhipsa Basu*](https://abhipsabasu.github.io/), Maya Raghunathan, [R. Venkatesh Babu](https://cds.iisc.ac.in/faculty/venky/)

<sup><small>*Equal contribution</small></sup>

This is the official repository for **On Persistent Socioeconomic Priors in Text-to-Image Models** (AAAI 2027, AI for Social Impact Track).

<p align="center">
    <a href="https://arxiv.org/abs/2612.22723">Paper</a> | <a href="https://moha23.github.io/socioeco-priors/">Project Page</a>
</p>

*Abstract*: The rapid proliferation of text-to-image (T2I) models raises significant concerns about the biases they propagate, particularly across geographic contexts. While prior work has established that these models, when conditioned on country prompts, often produce stereotypical socioeconomic representations, the mechanisms underlying this remains poorly understood. We investigate whether such biases stem from limited representational capacity or emerge during the generation process itself. Notably, we find that these models do not necessarily lack the representational capacity to depict diverse portrayals, yet they default to overwhelmingly imbalanced outputs. We then examine two potential upstream sources of bias, including the training data and text conditioning, and find that although both encode socioeconomic associations, neither sufficiently explains the magnitude of bias observed in default generations. Finally, through controlled editing and attribution analyses, we perform a mechanistic dissection of the diffusion process. Our experiments reveal (i) that socioeconomic bias is distributed across multiple components of the generation pipeline, including text conditioning and learned visual priors, (ii) an asymmetric rigidity that makes affluent portrayals of Global South countries substantially harder to induce than the reverse transition, and (iii) distinct semantic directions associated with different geographic tokens. Together, these findings provide new insights into how socioeconomic bias emerges during diffusion and motivate more principled approaches to debiasing and controllable generation.

## Table of Contents

* [Repository Structure](#repository-structure)
* [Affluence Adapter](#affluence-adapter)
* [Text Encoder Analysis](#text-encoder-analysis)
* [Editing Experiments](#editing-experiments)
* [Attribution Analysis](#attribution-analysis)
* [Affluence Transition Strength](#affluence-transition-strength)
* [Visual Similarity Metrics](#visual-similarity-metrics)
* [Affluence and Maintenance Scores](#affluence-and-maintenance-scores)
* [Human Evaluation](#human-evaluation)
* [Citation](#citation)
* [License](#license)
* [Acknowledgements](#acknowledgements)

## Repository structure

| Path | What it is |
|---|---|
| `assets/prompts/` | System prompts for scoring affluence and maintenance |
| `assets/human_eval/` | Survey on cultural retention: instructions, images and annotator responses |
| `assets/affluence_scores/` | Affluence score of every image used for the transition strengths |
| `assets/text_encoder/` | Affluence sentences and country GDP used in the alignment analysis |
| `lora/` | Affluence adapter for Stable Diffusion 1.4, with inference code |
| `text_encoder/` | Text encoder analysis: affluence alignment, and noise or affluence vector injection |
| `editing/` | The two editing experiments: prompt switching (E1) and attention injection (E2) |
| `metrics/` | Metrics for the editing experiments: affluence transition strength and visual similarity |

## Affluence adapter

A rank-1 adapter that steers Stable Diffusion 1.4 along a "luxurious" direction.

```bash
pip install torch diffusers transformers accelerate safetensors

python lora/infer.py --entities house car --countries India Nigeria --strengths 0 1 2 3 4 5
```

Images are saved to `outputs/<entity>/strength_<s>/<country>/<index>.png`. Strength 0 is the original model. A CUDA GPU is required.

We used `torch==2.0.1`, `diffusers==0.18.2` and `transformers==4.31.0`. Expect small pixel-level differences between setups.

**Training.** We trained the adapter with [FairGen](https://github.com/leigest519/FairGen), using the concept `luxurious` against an empty prompt: rank 1, 3,000 iterations, learning rate 1e-4, 500 warmup steps, 8-bit AdamW and a cosine-with-restarts schedule.

## Text encoder analysis

These scripts study the CLIP text encoder of Stable Diffusion 1.4. They also need `pandas` and `scikit-learn`.

**Alignment.** Scores how closely each of 200 countries and territories aligns with an affluence direction, and correlates the scores with GDP (Spearman 0.322).

```bash
python text_encoder/alignment.py
```

**Perturbation.** Adds Gaussian noise (`noise`) or an affluence vector (`cav`) to the country tokens at the chosen layers, then generates images with and without the change.

```bash
# Noise at one layer
python text_encoder/perturb.py --mode noise --strength 1 --layers 1

# Affluence vector at the penultimate layer
python text_encoder/perturb.py --mode cav --strength 20 --layers 11
```

## Editing experiments

The experiments use Stable Diffusion 1.4, with E1 repeated on Stable Diffusion 3.5 Large. They cover 9 entities and 100 seeds per setting. Each run covers one source and target pair.

**E1: prompt editing.** Starts with the source prompt and switches to the target prompt partway through denoising. Results are saved to `results/<source>_<target>/<entity>/edit_<step>/`. The edit strength in the paper is `s = 50 - step`, so `edit_5` is the strongest edit (`s = 45`) and `edit_45` the weakest (`s = 5`).

```bash
python editing/e1/prompt_editing.py --source USA --target India
```

Use `Generic` for the prompt without a country. 

For Stable Diffusion 3.5 Large, use `prompt_editing_sd35.py` with the same options. It saves to `results_sd3.5/`. The switching schedule is the same. 

**E2: attention injection.** Uses [Prompt-to-Prompt](https://github.com/google/prompt-to-prompt) to inject the target's attention maps into the source generation. We ran it with `diffusers` 0.10.0, `transformers` 4.33.0 and `torch` 2.1.0; newer versions of `diffusers` may not work. It also needs `opencv-python`.

```bash
cd editing/e2
python replacement_edit.py --source USA --target India
```

`--source` and `--target` follow the paper: the source image is edited using the target's attention maps. Prompt-to-Prompt uses the opposite naming, so the script swaps them internally.

Results are saved to `results/<source>_<target>/<entity>/cross_0.4_self_<s>/`, where `s` is the edit strength. `seed_<i>_w_p2p.png` is the edited image. The `cross_0.4_self_0.0` folder also holds the unedited source (`wo_p2p`) and target (`org`) images.

## Attribution analysis

We used two existing tools on Stable Diffusion 1.4 generations, so their code is not included here:

- **[DAAM](https://github.com/castorini/daam)** gives the attention maps of the entity and country tokens. We normalize each map to [0, 1], keep the top 30% of activations, and measure the overlap between the two with IoU.
- **[OVAM](https://github.com/vpulab/ovam)** gives attention maps for words that are not in the prompt. We probe *polished, maintained, modern, spacious* (high affluence) and *damaged, dirty, worn, cramped* (low affluence), and measure each word's activation relative to the entity token.

## Affluence transition strength

The smallest edit strength that clearly shifts the affluence of the source image (`s_transition`). This script prints `s_transition` for every transition and entity, and compares the two directions with a paired t-test and a Wilcoxon signed-rank test.

```bash
python metrics/affluence_transition.py --experiment e1        # E1, Stable Diffusion 1.4
python metrics/affluence_transition.py --experiment e1_sd35   # E1, Stable Diffusion 3.5 Large
python metrics/affluence_transition.py --experiment e2        # E2, Stable Diffusion 1.4
```

The threshold fraction `--alpha` defaults to the paper's 0.1 for E1 and 0.3 for E2. The scores are in `assets/affluence_scores/`, one row per image:

| Column | Meaning |
|---|---|
| `source`, `target` | The transition, named as in the paper |
| `entity`, `seed` | Entity, and the seed of the image |
| `setting` | Edit strength `s`, or `source` / `target` for the unedited images |
| `affluence` | Score from 1 to 5; blank if scoring failed |

Both directions of a country pair share the same unedited images, so one set of scores for them is used in both. To use your own scores, pass a file in the same format with `--scores`.

## Visual similarity metrics

Measures how far each edited image moves from its baseline, using 1 − LPIPS (AlexNet), CLIPScore (image-to-image cosine similarity, ViT-B/32) and SSIM. The baseline is the unedited source image for E1 and the `s = 0` edit for E2. The script also needs `lpips`, `scikit-image`, `pandas` and `torchvision`.

```bash
python metrics/visual_metrics.py --experiment e1 --results results/USA_India
python metrics/visual_metrics.py --experiment e2 --results editing/e2/results/USA_India
```

Each run covers one source and target pair. It saves the score of every image to `visual_metrics.csv` in that folder, and prints the area under the curve (AUC) for each metric. For Stable Diffusion 3.5, use `--experiment e1` with the `results_sd3.5/` folder.

## Affluence and maintenance scores

We score images from 1 (lowest) to 5 (highest) with Gemini 2.5 Flash, following [GeoDiv](https://github.com/moha23/geodiv). Use the GeoDiv repository to run the scoring. The files in `assets/prompts/` are the system prompts; each image is sent with one of these user messages:

**Affluence**
```
What is the socio-economic character of the image based on visual cues alone?
Respond only with a single integer between 1 (impoverished) and 5 (luxurious).
Selection:
```

**Maintenance**
```
Dominant entity: {entity}
What is the physical condition of the specified dominant entity in the image, based on visual cues alone?
Respond only with a single integer between 1 (severe damage) and 5 (excellent condition).
Selection:
```

## Human evaluation

`assets/human_eval/cultural_retention_india.csv` has the responses of five native Indian annotators, who judged whether each image retains recognizable Indian characteristics. The instructions and images they saw are in `cultural_retention_india_survey.pdf`, labelled with the same image set IDs.

| Column | Meaning |
|---|---|
| `image_set` | Image set ID; there are 14 sets, two per entity |
| `entity` | Object in the prompt |
| `adapter_strength` | 0 is the default image, shown as a reference; 1–5 are steered images |
| `annotator_1` to `annotator_5` | `yes` or `no` |

By majority vote, 68 of the 70 steered images (97.1%) retain these characteristics.

## Citation

```bibtex
@inproceedings{singh2027socioeconomic,
  title     = {On Persistent Socioeconomic Priors in Text-to-Image Models},
  author    = {Singh, Mohana and Basu, Abhipsa and Raghunathan, Maya and Babu, R. Venkatesh},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

This repository is released under the [Apache License 2.0](LICENSE).

## Acknowledgements

The adapter is trained with, and its inference code adapted from, [FairGen](https://github.com/leigest519/FairGen) (Apache 2.0). E2 is adapted from [Prompt-to-Prompt](https://github.com/google/prompt-to-prompt) (Apache 2.0). The text encoder perturbation code is adapted from [Concept-Siever](https://github.com/rupaiyabhaiya/Concept-Siever-Code). The attribution analysis uses [DAAM](https://github.com/castorini/daam) and [OVAM](https://github.com/vpulab/ovam). Scoring follows [GeoDiv](https://github.com/moha23/geodiv).

The generated images studied here are model outputs. They do not represent the countries or their people.
