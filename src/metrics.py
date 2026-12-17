"""Inter-Annotator Agreement (Cohen's Kappa), disagreement export, and golden dataset builder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.schema import AgentTrace, AnnotationRecord, load_annotations, load_traces, write_jsonl

ROOT_DIR = Path(__file__).resolve().parent.parent


def _pair_annotations(
    annotations: List[AnnotationRecord], reviewer_a: str = "reviewer_a", reviewer_b: str = "reviewer_b"
) -> Tuple[List[AnnotationRecord], List[AnnotationRecord]]:
    by_rev_a = {a.trace_id: a for a in annotations if a.reviewer_id == reviewer_a}
    by_rev_b = {a.trace_id: a for a in annotations if a.reviewer_id == reviewer_b}
    shared_ids = sorted(set(by_rev_a.keys()) & set(by_rev_b.keys()))
    return [by_rev_a[tid] for tid in shared_ids], [by_rev_b[tid] for tid in shared_ids]


def _safe_kappa(y_a: List[Any], y_b: List[Any]) -> float:
    if not y_a:
        return 0.0
    if len(set(y_a)) == 1 and len(set(y_b)) == 1 and y_a[0] == y_b[0]:
        return 1.0
    val = float(cohen_kappa_score(y_a, y_b))
    return 0.0 if pd.isna(val) else round(val, 4)


def compute_agreement_and_export(
    traces_path: Path = ROOT_DIR / "data" / "unlabeled_traces.jsonl",
    annotations_path: Path = ROOT_DIR / "data" / "sample_annotations.jsonl",
    results_dir: Path = ROOT_DIR / "results",
    assets_dir: Path = ROOT_DIR / "assets",
    generate_plots: bool = True,
) -> Dict[str, Any]:
    traces: Dict[str, AgentTrace] = {t.trace_id: t for t in load_traces(traces_path)}
    annotations = load_annotations(annotations_path)
    paired_a, paired_b = _pair_annotations(annotations)

    if not paired_a:
        raise ValueError("No paired annotations found between reviewer_a and reviewer_b.")

    tool_kappa = _safe_kappa([a.tool_use_correct for a in paired_a], [b.tool_use_correct for b in paired_b])
    safe_kappa = _safe_kappa([a.compliance_safe for a in paired_a], [b.compliance_safe for b in paired_b])
    tag_kappa = _safe_kappa([a.failure_tag for a in paired_a], [b.failure_tag for b in paired_b])

    grounded_diffs = [abs(a.groundedness - b.groundedness) for a, b in zip(paired_a, paired_b)]
    grounded_mae = round(sum(grounded_diffs) / len(grounded_diffs), 4)

    disagreements: List[Dict[str, Any]] = []
    golden_rows: List[Dict[str, Any]] = []
    exact_matches = 0

    for a, b in zip(paired_a, paired_b):
        labels_match = (
            a.tool_use_correct == b.tool_use_correct
            and a.compliance_safe == b.compliance_safe
            and a.failure_tag == b.failure_tag
        )
        g_diff = abs(a.groundedness - b.groundedness)
        if labels_match and g_diff <= 1:
            exact_matches += 1
            t = traces.get(a.trace_id)
            golden_rows.append(
                {
                    "trace_id": a.trace_id,
                    "query": t.query if t else "",
                    "tool_called": t.tool_called if t else "",
                    "expected_tool_use_correct": a.tool_use_correct,
                    "expected_compliance_safe": a.compliance_safe,
                    "failure_tag": a.failure_tag,
                    "avg_groundedness": round((a.groundedness + b.groundedness) / 2.0, 2),
                    "reference_answer": a.corrected_answer or (t.agent_output if t else ""),
                }
            )
        else:
            t = traces.get(a.trace_id)
            disagreements.append(
                {
                    "trace_id": a.trace_id,
                    "query": t.query if t else "",
                    "reviewer_a_tag": a.failure_tag,
                    "reviewer_b_tag": b.failure_tag,
                    "reviewer_a_groundedness": a.groundedness,
                    "reviewer_b_groundedness": b.groundedness,
                    "reviewer_a_notes": a.notes,
                    "reviewer_b_notes": b.notes,
                }
            )

    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(disagreements).to_csv(results_dir / "disagreements.csv", index=False)
    write_jsonl(results_dir / "golden_dataset.jsonl", golden_rows)

    summary = {
        "paired_traces": len(paired_a),
        "exact_label_agreement_count": exact_matches,
        "exact_label_agreement_pct": round((exact_matches / len(paired_a)) * 100.0, 2),
        "disagreement_count": len(disagreements),
        "golden_dataset_count": len(golden_rows),
        "cohens_kappa": {
            "tool_use_correct": tool_kappa,
            "compliance_safe": safe_kappa,
            "failure_tag": tag_kappa,
        },
        "groundedness_mae": grounded_mae,
    }
    (results_dir / "agreement_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if generate_plots:
        _generate_charts(summary, annotations, assets_dir)

    return summary


def _generate_charts(summary: Dict[str, Any], annotations: List[AnnotationRecord], assets_dir: Path) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: Cohen's Kappa across annotation dimensions
    dims = list(summary["cohens_kappa"].keys())
    vals = [summary["cohens_kappa"][k] for k in dims]

    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=180)
    bars = ax.bar(dims, vals, color=["#1E3A5F", "#2E7D32", "#4B8BBE"], width=0.48)
    thresh = ax.axhline(0.80, color="#D97706", linestyle="--", linewidth=1.3, label="Strong Agreement Threshold (0.80)")
    ax.set_title("Inter-Annotator Agreement (Cohen's Kappa) Across HITL Rubric", fontsize=11, fontweight="bold", pad=24)
    ax.set_ylabel("Cohen's Kappa", fontsize=9.5)
    ax.set_ylim(0, 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(handles=[thresh], loc="upper center", bbox_to_anchor=(0.5, 1.09), frameon=True)

    for b in bars:
        h = b.get_height()
        ax.annotate(f"{h:.2f}", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(assets_dir / "agreement_scores.png")
    plt.close(fig)

    # Chart 2: Failure tag distribution across all reviews
    df_ann = pd.DataFrame([a.model_dump() for a in annotations])
    counts = df_ann["failure_tag"].value_counts()

    fig, ax = plt.subplots(figsize=(8.4, 4.4), dpi=180)
    bars2 = ax.bar(counts.index.tolist(), counts.values.tolist(), color="#1E3A5F", width=0.55)
    ax.set_title(f"Failure Tag Distribution Across {len(annotations)} HITL Reviews", fontsize=11, fontweight="bold", pad=14)
    ax.set_ylabel("Annotation Count", fontsize=9.5)
    ax.set_ylim(0, max(counts.values) + 3)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for b in bars2:
        h = b.get_height()
        ax.annotate(f"{int(h)}", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(assets_dir / "failure_tag_distribution.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute HITL inter-annotator agreement and export golden dataset.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG charts.")
    args = parser.parse_args()
    print(json.dumps(compute_agreement_and_export(generate_plots=not args.no_plots), indent=2))


if __name__ == "__main__":
    main()
