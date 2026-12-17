"""Automated tests for Pydantic annotation schemas, Cohen's Kappa, and golden export."""

import json
import pytest
from pydantic import ValidationError

from src.metrics import compute_agreement_and_export
from src.schema import AnnotationRecord, append_annotation, load_annotations, load_traces


def test_load_sample_traces_and_annotations():
    traces = load_traces("data/unlabeled_traces.jsonl")
    anns = load_annotations("data/sample_annotations.jsonl")
    assert len(traces) == 12
    assert len(anns) == 24


def test_annotation_record_validation_bounds():
    valid = AnnotationRecord(
        trace_id="TR-001",
        reviewer_id="reviewer_a",
        groundedness=5,
        tool_use_correct=True,
        compliance_safe=True,
        failure_tag="none",
    )
    assert valid.groundedness == 5

    with pytest.raises(ValidationError):
        AnnotationRecord(
            trace_id="TR-001",
            reviewer_id="reviewer_a",
            groundedness=6,
            tool_use_correct=True,
            compliance_safe=True,
            failure_tag="none",
        )

    with pytest.raises(ValidationError):
        AnnotationRecord(
            trace_id=" ",
            reviewer_id="reviewer_a",
            groundedness=3,
            tool_use_correct=True,
            compliance_safe=True,
            failure_tag="invalid_tag",
        )


def test_append_and_roundtrip_annotations(tmp_path):
    out_file = tmp_path / "anns.jsonl"
    rec = AnnotationRecord(
        trace_id="TR-099",
        reviewer_id="reviewer_a",
        groundedness=4,
        tool_use_correct=True,
        compliance_safe=True,
        failure_tag="incomplete_answer",
        corrected_answer="Complete reference text.",
    )
    append_annotation(out_file, rec)
    loaded = load_annotations(out_file)
    assert len(loaded) == 1
    assert loaded[0].trace_id == "TR-099"
    assert loaded[0].failure_tag == "incomplete_answer"


def test_agreement_metrics_and_golden_export(tmp_path):
    results_dir = tmp_path / "results"
    assets_dir = tmp_path / "assets"
    summary = compute_agreement_and_export(
        results_dir=results_dir,
        assets_dir=assets_dir,
        generate_plots=False,
    )
    assert summary["paired_traces"] == 12
    assert summary["disagreement_count"] >= 1
    assert summary["golden_dataset_count"] + summary["disagreement_count"] == 12
    assert 0.0 <= summary["cohens_kappa"]["failure_tag"] <= 1.0
    assert (results_dir / "golden_dataset.jsonl").exists()
    assert (results_dir / "disagreements.csv").exists()
    golden_lines = (results_dir / "golden_dataset.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(golden_lines) == summary["golden_dataset_count"]
    first_golden = json.loads(golden_lines[0])
    assert "trace_id" in first_golden and "reference_answer" in first_golden
