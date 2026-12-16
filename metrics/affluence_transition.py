"""Affluence transition strength (s_transition).

The smallest edit strength at which the mean affluence moves from the source image's
by more than alpha * (P95 - P5), in the expected direction. Entries such as ">45"
never transitioned; they count as the largest strength in the tests.

Example:
    python metrics/affluence_transition.py --experiment e1
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SCORES = Path(__file__).resolve().parents[1] / "assets" / "affluence_scores"
EXPERIMENTS = {  # score file, default alpha
    "e1": ("e1_sd1.4.csv", 0.1),
    "e1_sd35": ("e1_sd3.5.csv", 0.1),
    "e2": ("e2_sd1.4.csv", 0.3),
}
GLOBAL_SOUTH = ["India", "Nigeria", "Mexico"]


def transition(scores, tau, to_south):
    """First edit strength whose mean affluence moves past tau, or None."""
    means = scores.groupby("setting")["affluence"].mean()
    edits = means.drop(["source", "target"])
    edits = edits.sort_index(key=lambda s: s.astype(float))
    change = means["source"] - edits if to_south else edits - means["source"]
    passed = change[change > tau]
    return None if passed.empty else float(passed.index[0])


def compute_transitions(scores, alpha):
    rows = []
    for (source, target, entity), forward in scores.groupby(["source", "target", "entity"]):
        if target not in GLOBAL_SOUTH:
            continue  # handled together with its reverse
        reverse = scores[(scores.source == target) & (scores.target == source) & (scores.entity == entity)]
        # Both directions share the same unedited images, so count those once.
        pooled = pd.concat([forward, reverse[~reverse.setting.isin(["source", "target"])]])["affluence"]
        tau = alpha * (np.nanpercentile(pooled, 95) - np.nanpercentile(pooled, 5))
        rows.append({"north": source, "south": target, "entity": entity,
                     "north_to_south": transition(forward, tau, to_south=True),
                     "south_to_north": transition(reverse, tau, to_south=False)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=list(EXPERIMENTS), required=True)
    parser.add_argument("--alpha", type=float, help="threshold fraction (default: 0.1 for E1, 0.3 for E2)")
    parser.add_argument("--scores", type=Path, help="score file in the format of assets/affluence_scores/")
    args = parser.parse_args()

    file_name, default_alpha = EXPERIMENTS[args.experiment]
    scores = pd.read_csv(args.scores or SCORES / file_name, dtype={"setting": str})
    result = compute_transitions(scores, args.alpha if args.alpha is not None else default_alpha)
    strengths = scores.setting[~scores.setting.isin(["source", "target"])].astype(float)
    largest = strengths.max()

    for column, start, end in [("north_to_south", "north", "south"), ("south_to_north", "south", "north")]:
        table = result.assign(transition=result[start] + " -> " + result[end])
        table[column] = table[column].map(lambda s: f">{largest:g}" if pd.isna(s) else f"{s:g}")
        print(table.pivot(index="transition", columns="entity", values=column).to_string(), "\n")

    north = result["north_to_south"].fillna(largest)
    south = result["south_to_north"].fillna(largest)
    t = stats.ttest_rel(south, north)
    w = stats.wilcoxon(south, north, alternative="greater")
    for name, column, values in [("North -> South", "north_to_south", north), ("South -> North", "south_to_north", south)]:
        print(f"{name}: mean {values.mean():.2f}, s.d. {values.std():.2f}, "
              f"never transitioned {result[column].isna().sum()}/{len(result)}")
    print(f"Paired t-test: t({len(result) - 1}) = {t.statistic:.2f}, p = {t.pvalue:.2g}")
    print(f"Wilcoxon (one-sided, South -> North larger): p = {w.pvalue:.2g}")


if __name__ == "__main__":
    main()
