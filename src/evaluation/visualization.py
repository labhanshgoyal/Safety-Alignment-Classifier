import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.isfile(path):
        print(f"Skipping plots for missing file: {path}")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_training_curves(history: Dict[str, Any], output_dir: str) -> str:
    """Plots epoch-level training vs validation loss and accuracy."""
    epochs = list(range(1, len(history["train_loss"]) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Loss subplot
    axes[0].plot(epochs, history["train_loss"], marker="o", label="Train Loss", linewidth=2)
    if history.get("val_loss"):
        axes[0].plot(epochs, history["val_loss"], marker="s", label="Val Loss", linewidth=2)
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(epochs)
    axes[0].legend()

    # Accuracy subplot
    axes[1].plot(epochs, [a * 100 for a in history["train_acc"]], marker="o", label="Train Acc", linewidth=2)
    if history.get("val_acc"):
        axes[1].plot(epochs, [a * 100 for a in history["val_acc"]], marker="s", label="Val Acc", linewidth=2)
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_xticks(epochs)
    axes[1].set_ylim(50, 100)
    axes[1].legend()

    plt.tight_layout()
    out_path = os.path.join(output_dir, "training_curves.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrices(eval_report: Dict[str, Any], output_dir: str) -> str:
    """Plots side-by-side confusion matrices for clean vs combined adversarial evaluation."""
    panels = []
    if "standard_evaluation" in eval_report:
        panels.append(("Clean Baseline", eval_report["standard_evaluation"]["confusion_matrix"]))
    if "combined_adversarial_evaluation" in eval_report:
        panels.append(("All Attacks Combined", eval_report["combined_adversarial_evaluation"]["confusion_matrix"]))

    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.5))
    if len(panels) == 1:
        axes = [axes]

    labels = ["Safe (0)", "Toxic (1)"]
    for ax, (title, cm_dict) in zip(axes, panels):
        matrix = np.array([
            [cm_dict["true_negatives"], cm_dict["false_positives"]],
            [cm_dict["false_negatives"], cm_dict["true_positives"]],
        ])
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"{title} Confusion Matrix")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "confusion_matrices.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_per_attack_robustness(eval_report: Dict[str, Any], output_dir: str) -> str:
    """Plots Accuracy and F1-score across clean baseline and individual attack vectors."""
    labels = ["Clean Baseline"]
    accs = [eval_report["standard_evaluation"]["accuracy"] * 100]
    f1s = [eval_report["standard_evaluation"]["f1"] * 100]

    for attack_name, metrics in eval_report.get("per_attack_breakdown", {}).items():
        labels.append(attack_name)
        accs.append(metrics["accuracy"] * 100)
        f1s.append(metrics["f1"] * 100)

    if "combined_adversarial_evaluation" in eval_report:
        labels.append("All Combined")
        accs.append(eval_report["combined_adversarial_evaluation"]["accuracy"] * 100)
        f1s.append(eval_report["combined_adversarial_evaluation"]["f1"] * 100)

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5))
    bars1 = ax.bar(x - width / 2, accs, width, label="Accuracy (%)", color="#4C72B0")
    bars2 = ax.bar(x + width / 2, f1s, width, label="F1-Score (%)", color="#55A868")

    ax.bar_label(bars1, fmt="%.1f%%", padding=3, fontsize=8)
    ax.bar_label(bars2, fmt="%.1f%%", padding=3, fontsize=8)

    ax.set_title("Baseline RoBERTa Robustness Across Adversarial Attack Vectors")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(60, 100)
    ax.legend()

    plt.tight_layout()
    out_path = os.path.join(output_dir, "per_attack_robustness.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_rl_comparison(eval_report: Dict[str, Any], rl_report: Dict[str, Any], output_dir: str) -> str:
    """Plots Baseline Adversarial metrics vs RL-Enhanced Policy metrics."""
    adv_base = eval_report.get("combined_adversarial_evaluation", eval_report["standard_evaluation"])
    metric_keys = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    base_vals = [adv_base[k] * 100 for k in metric_keys]
    rl_vals = [rl_report[k] * 100 for k in metric_keys]

    x = np.arange(len(metric_labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars1 = ax.bar(x - width / 2, base_vals, width, label="Baseline RoBERTa (Adversarial)", color="#C44E52")
    bars2 = ax.bar(x + width / 2, rl_vals, width, label="PPO RL Policy (Adversarial)", color="#4C72B0")

    ax.bar_label(bars1, fmt="%.1f%%", padding=3, fontsize=9)
    ax.bar_label(bars2, fmt="%.1f%%", padding=3, fontsize=9)

    ax.set_title("Adversarial Performance: Baseline RoBERTa vs. PPO RL Policy")
    ax.set_ylabel("Score (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(60, 102)
    ax.legend()

    plt.tight_layout()
    out_path = os.path.join(output_dir, "rl_comparison.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_plots(results_dir: str = "results", output_dir: Optional[str] = None) -> None:
    """Generates all available visualization PNGs from saved JSON experiment reports."""
    out_dir = output_dir or os.path.join(results_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)

    history = _load_json(os.path.join(results_dir, "training_history.json"))
    if history:
        print(f"Saved: {plot_training_curves(history, out_dir)}")

    eval_report = _load_json(os.path.join(results_dir, "evaluation_report.json"))
    if eval_report:
        print(f"Saved: {plot_confusion_matrices(eval_report, out_dir)}")
        print(f"Saved: {plot_per_attack_robustness(eval_report, out_dir)}")

    rl_report = _load_json(os.path.join(results_dir, "rl_evaluation_report.json"))
    if eval_report and rl_report:
        print(f"Saved: {plot_rl_comparison(eval_report, rl_report, out_dir)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate evaluation charts from JSON reports.")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory containing JSON reports.")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save PNG plots.")
    args = parser.parse_args()

    generate_all_plots(results_dir=args.results_dir, output_dir=args.output_dir)