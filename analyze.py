import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve
)

from sklearn.calibration import calibration_curve

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--out",
        default="final_results"
    )

    p.add_argument(
        "--bootstrap",
        type=int,
        default=1000
    )

    a = p.parse_args()

    out = Path(a.out)
    fig = out / "figures"

    fig.mkdir(exist_ok=True)

    m = pd.read_csv(
        out / "tokens.csv",
        keep_default_na=False
    )

    m = m[
        m.split == "test"
    ].reset_index(drop=True)

    y = m.label.to_numpy()

    groups, inv = np.unique(
        m.image,
        return_inverse=True
    )

    rng = np.random.default_rng(2026)

    metrics = pd.read_csv(
        out / "metrics.csv"
    )

    scores = {}
    cats = []
    onset = []

    print("Analyzing held-out predictions", flush=True)

    for row in metrics.itertuples():
        tag = (
            f"{row.features}_"
            f"{row.model}_"
            f"{row.seed}"
        )

        with np.load(
            out / "predictions" / f"{tag}.npz"
        ) as d:
            s = d["score"]
            threshold = float(d["threshold"])

        pred = s >= threshold

        assert len(s) == len(y)

        for c in [
            "object",
            "attribute",
            "relationship",
            "scene"
        ]:
            mask = (
                m.category
                .str.split("|", regex=False)
                .map(lambda x: c in x)
                .to_numpy()
            )

            cats.append({
                "tag": tag,
                "category": c,
                "n": int(mask.sum()),
                "recall": (
                    pred[mask].mean()
                    if mask.any()
                    else np.nan
                )
            })

        mask = (
            m.onset.astype(str)
            .str.lower()
            .eq("true")
            .to_numpy()
        )

        onset.append({
            "tag": tag,
            "n": int(mask.sum()),
            "recall": (
                pred[mask].mean()
                if mask.any()
                else np.nan
            )
        })

        # Seed 42 is fixed for paired inference.
        if row.seed == 42:
            scores[
                f"{row.features}_{row.model}"
            ] = s

    pd.DataFrame(cats).to_csv(
        out / "categories.csv",
        index=False
    )

    pd.DataFrame(onset).to_csv(
        out / "onsets.csv",
        index=False
    )

    metrics.groupby(
        ["features", "model"]
    )[
        ["ap", "auroc", "f1", "precision", "recall"]
    ].agg(
        ["mean", "std"]
    ).to_csv(
        out / "seed_summary.csv"
    )

    # Shared image-level bootstrap samples.
    draws = rng.multinomial(
        len(groups),
        np.full(len(groups), 1 / len(groups)),
        size=a.bootstrap
    )

    boot = {}
    ci = []

    for tag, s in scores.items():
        print(
            f"Bootstrapping {tag}",
            flush=True
        )

        order = np.argsort(
            -s,
            kind="stable"
        )

        sy = y[order]
        gi = inv[order]

        ends = np.r_[
            np.flatnonzero(
                np.diff(s[order]) != 0
            ),
            len(y) - 1
        ]

        vals = []

        for counts in draws:
            w = counts[gi]

            tp = np.cumsum(
                w * sy
            )[ends]

            fp = np.cumsum(
                w * (1 - sy)
            )[ends]

            P = tp[-1]
            N = fp[-1]

            if P == 0 or N == 0:
                vals.append([np.nan, np.nan])
                continue

            ap = np.sum(
                np.diff(np.r_[0, tp])
                / P
                * tp
                / np.maximum(tp + fp, 1)
            )

            tpr = np.r_[0, tp / P]
            fpr = np.r_[0, fp / N]

            if hasattr(np, "trapezoid"):
                auc = np.trapezoid(tpr, fpr)
            else:
                auc = np.trapz(tpr, fpr)

            vals.append([ap, auc])

        b = np.array(vals)
        boot[tag] = b

        estimates = [
            average_precision_score(y, s),
            roc_auc_score(y, s)
        ]

        for j, k in enumerate(["ap", "auroc"]):
            lo, hi = np.nanpercentile(
                b[:, j],
                [2.5, 97.5]
            )

            ci.append({
                "tag": tag,
                "metric": k,
                "estimate": estimates[j],
                "lower": lo,
                "upper": hi
            })

        print(
            f"Bootstrap complete: {tag}",
            flush=True
        )

    pd.DataFrame(ci).to_csv(
        out / "confidence_intervals.csv",
        index=False
    )

    comparisons = []

    pairs = [
        (
            "hidden_logistic",
            "uncertainty_logistic"
        ),
        (
            "observable_pre_logistic",
            "uncertainty_logistic"
        ),
        (
            "combined_pre_logistic",
            "hidden_logistic"
        ),
        (
            "candidate_logistic",
            "combined_pre_logistic"
        ),
        (
            "combined_pre_mlp",
            "combined_pre_logistic"
        )
    ]

    for b, c in pairs:
        if b not in boot or c not in boot:
            continue

        for j, k in enumerate(["ap", "auroc"]):
            delta = (
                boot[b][:, j]
                - boot[c][:, j]
            )

            lo, hi = np.nanpercentile(
                delta,
                [2.5, 97.5]
            )

            fn = [
                average_precision_score,
                roc_auc_score
            ][j]

            comparisons.append({
                "model": b,
                "baseline": c,
                "metric": k,
                "delta": (
                    fn(y, scores[b])
                    - fn(y, scores[c])
                ),
                "lower": lo,
                "upper": hi
            })

    pd.DataFrame(comparisons).to_csv(
        out / "paired_comparisons.csv",
        index=False
    )

    # Precision-recall curves.
    plt.figure(figsize=(8, 6))

    selected = [
        "uncertainty_logistic",
        "visual_logistic",
        "hidden_logistic",
        "combined_pre_logistic",
        "candidate_logistic",
        "combined_pre_mlp"
    ]

    for tag, s in scores.items():
        if tag in selected:
            pr, re, _ = precision_recall_curve(y, s)
            plt.plot(re, pr, label=tag)

    plt.axhline(
        y.mean(),
        ls="--",
        label="Prevalence"
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(fontsize=8)
    plt.tight_layout()

    plt.savefig(
        fig / "precision_recall.png",
        dpi=200
    )

    plt.close()

    # Feature ablation plot.
    plt.figure(figsize=(10, 6))

    pivot = metrics.groupby(
        ["features", "model"]
    ).ap.mean().unstack()

    pivot.plot.bar(ax=plt.gca())

    plt.axhline(y.mean(), ls="--")
    plt.ylabel("Test average precision")
    plt.xlabel("Feature configuration")
    plt.tight_layout()

    plt.savefig(
        fig / "ablation.png",
        dpi=200
    )

    plt.close()

    # Raw-score calibration.
    plt.figure(figsize=(6, 6))

    plt.plot([0, 1], [0, 1], ls="--")

    for tag in [
        "combined_pre_logistic",
        "candidate_logistic",
        "combined_pre_mlp"
    ]:
        if tag in scores:
            f, p = calibration_curve(
                y,
                scores[tag],
                n_bins=10,
                strategy="quantile"
            )

            plt.plot(
                p,
                f,
                marker="o",
                label=tag
            )

    plt.xlabel("Raw predicted score")
    plt.ylabel("Observed positive fraction")
    plt.legend(fontsize=8)
    plt.tight_layout()

    plt.savefig(
        fig / "raw_calibration.png",
        dpi=200
    )

    plt.close()

    # Learning curves use validation data.
    if (out / "learning.csv").exists():
        l = pd.read_csv(
            out / "learning.csv"
        )

        plt.figure(figsize=(8, 6))

        for name, d in l.groupby("features"):
            d = d.sort_values("train_images")

            plt.plot(
                d.train_images,
                d.ap,
                marker="o",
                label=name
            )

        plt.xlabel("Training images")
        plt.ylabel("Validation average precision")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            fig / "learning.png",
            dpi=200
        )

        plt.close()

    print(
        "\nTest prevalence:",
        y.mean(),
        flush=True
    )

    print(
        "\nFINAL CLASSIFIER RESULTS",
        flush=True
    )

    print(
        metrics[
            [
                "features",
                "model",
                "seed",
                "ap",
                "auroc",
                "precision",
                "recall",
                "f1"
            ]
        ].to_string(index=False),
        flush=True
    )

    print("\nANALYSIS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
