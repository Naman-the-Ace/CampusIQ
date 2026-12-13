"""Matplotlib figures generated only from executed evaluation artifacts."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.helpers import PROJECT_ROOT

MODELS = (
    ("A_word_tfidf", "A: Word TF-IDF"),
    ("B_sentence_embeddings", "B: Dense"),
    ("C_hybrid_without_typo", "C: Hybrid, no correction"),
    ("D_hybrid_with_typo", "D: Hybrid + correction"),
)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_figures(summary: dict[str, Any], rows: list[dict[str, Any]], root: Path = PROJECT_ROOT) -> dict[str, str]:
    destination = root / "reports" / "figures"
    destination.mkdir(parents=True, exist_ok=True)
    paths = {name: str(destination / name) for name in (
        "model_comparison.png", "recall_at_k.png", "threshold_tradeoff.png",
        "score_distribution.png", "action_confusion_matrix.png",
    )}
    retrieval = summary["ablation"]["retrieval"]

    query_types = ("direct", "paraphrase", "typo")
    x = np.arange(len(MODELS))
    width = 0.24
    fig, ax = plt.subplots(figsize=(11, 6))
    for index, query_type in enumerate(query_types):
        values = [retrieval[key]["by_query_type"][query_type]["top1_accuracy"] for key, _ in MODELS]
        ax.bar(x + (index - 1) * width, values, width, label=query_type.title())
    ax.set_title("Final Test Retrieval Ablation: Top-1 Accuracy by Query Type")
    ax.set_xlabel("Retrieval model")
    ax.set_ylabel("Top-1 accuracy (proportion of 12 queries per cohort)")
    ax.set_xticks(x, [label for _, label in MODELS], rotation=12, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Query cohort")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, Path(paths["model_comparison.png"]))

    recalls = ("recall_at_1", "recall_at_2", "recall_at_3")
    x = np.arange(len(recalls))
    width = 0.19
    fig, ax = plt.subplots(figsize=(10, 6))
    for index, (key, label) in enumerate(MODELS):
        values = [retrieval[key][metric] for metric in recalls]
        ax.bar(x + (index - 1.5) * width, values, width, label=label)
    ax.set_title("Final Test Answerable Retrieval: Recall at K (36 Queries)")
    ax.set_xlabel("Metric: expected FAQ present in top K")
    ax.set_ylabel("Recall (proportion)")
    ax.set_xticks(x, ["Recall@1", "Recall@2", "Recall@3"])
    ax.set_ylim(0, 1.05)
    ax.legend(title="Model", fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, Path(paths["recall_at_k.png"]))

    calibration = pd.read_csv(root / "reports" / "calibration_results.csv")
    selected_reject = summary["evaluation_configuration"]["confidence"]["reject_threshold"]
    tradeoff = calibration[
        (calibration["reject_threshold"] == selected_reject)
        & (~calibration["oos_guard_enabled"])
    ].sort_values("answer_threshold")
    fig, ax = plt.subplots(figsize=(10, 6))
    series = (
        ("answer_precision", "Answer precision"),
        ("answerable_coverage", "Answerable coverage"),
        ("oos_rejection_recall", "OOS rejection recall"),
        ("oos_false_acceptance_rate", "OOS false acceptance"),
    )
    for column, label in series:
        ax.plot(tradeoff["answer_threshold"], tradeoff[column], marker="o", label=label)
    ax.axvline(summary["evaluation_configuration"]["confidence"]["answer_threshold"], color="black", linestyle="--", label="Selected threshold")
    ax.set_title("Development-Data Calibration: Answer-Threshold Trade-off")
    ax.set_xlabel("Answer similarity threshold (cosine-based hybrid score)")
    ax.set_ylabel("Metric value (proportion)")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(title="Development metric")
    ax.grid(alpha=0.25)
    _save(fig, Path(paths["threshold_tradeoff.png"]))

    cohorts = ("answerable", "ambiguous", "out_of_scope")
    data = []
    for cohort in cohorts:
        if cohort == "answerable":
            selected = [row["top_score"] for row in rows if row["query_type"] in {"direct", "paraphrase", "typo"}]
        else:
            selected = [row["top_score"] for row in rows if row["query_type"] == cohort]
        data.append(selected)
    fig, ax = plt.subplots(figsize=(9, 6))
    box = ax.boxplot(data, tick_labels=["Answerable (n=36)", "Ambiguous (n=12)", "Out-of-scope (n=12)"], patch_artist=True)
    for patch, colour in zip(box["boxes"], ("#4c78a8", "#f58518", "#e45756")):
        patch.set_facecolor(colour)
    ax.set_title("Final Test Top Hybrid Similarity Distribution by Cohort")
    ax.set_xlabel("Query cohort")
    ax.set_ylabel("Top hybrid similarity score (not a probability)")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, Path(paths["score_distribution.png"]))

    matrix_dict = summary["full_system"]["overall"]["confusion_matrix"]
    actions = ("answer", "clarify", "reject")
    matrix = np.array([[matrix_dict[expected][predicted] for predicted in actions] for expected in actions])
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black", fontsize=13)
    ax.set_xticks(range(3), [action.title() for action in actions])
    ax.set_yticks(range(3), [action.title() for action in actions])
    ax.set_xlabel("Predicted action")
    ax.set_ylabel("Expected action")
    ax.set_title("Final Test Three-Class Decision Confusion Matrix (60 Queries)")
    fig.colorbar(image, ax=ax, label="Query count")
    _save(fig, Path(paths["action_confusion_matrix.png"]))
    return {name: str(Path(path).relative_to(root)) for name, path in paths.items()}
