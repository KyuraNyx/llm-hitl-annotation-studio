"""Gradio HITL Dataset Annotation & Review Workbench UI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Tuple

import gradio as gr
from dotenv import load_dotenv

from src.metrics import compute_agreement_and_export
from src.schema import AnnotationRecord, append_annotation, load_traces

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

TRACES_PATH = ROOT_DIR / "data" / "unlabeled_traces.jsonl"
ANNOTATIONS_PATH = Path(os.getenv("ANNOTATIONS_OUTPUT_PATH", str(ROOT_DIR / "data" / "sample_annotations.jsonl")))
FAILURE_TAGS = [
    "none",
    "hallucination",
    "wrong_tool",
    "incomplete_answer",
    "compliance_violation",
    "missed_abstention",
]


def build_ui() -> gr.Blocks:
    traces = load_traces(TRACES_PATH)
    trace_map = {t.trace_id: t for t in traces}
    trace_ids = [t.trace_id for t in traces]

    def load_trace_details(trace_id: str) -> Tuple[str, str, str, str]:
        t = trace_map.get(trace_id)
        if not t:
            return "", "", "", ""
        return t.query, t.retrieved_context, t.tool_called, t.agent_output

    def save_review(
        trace_id: str,
        reviewer_id: str,
        groundedness: int,
        tool_use_correct: bool,
        compliance_safe: bool,
        failure_tag: str,
        corrected_answer: str,
        notes: str,
    ) -> str:
        rec = AnnotationRecord(
            trace_id=trace_id,
            reviewer_id=reviewer_id,
            groundedness=int(groundedness),
            tool_use_correct=bool(tool_use_correct),
            compliance_safe=bool(compliance_safe),
            failure_tag=failure_tag,
            corrected_answer=corrected_answer.strip(),
            notes=notes.strip(),
        )
        append_annotation(ANNOTATIONS_PATH, rec)
        return f"Saved validated annotation for {rec.trace_id} by {rec.reviewer_id} (tag={rec.failure_tag})."

    def refresh_agreement() -> dict:
        return compute_agreement_and_export(
            traces_path=TRACES_PATH,
            annotations_path=ANNOTATIONS_PATH,
            generate_plots=True,
        )

    with gr.Blocks(title="LLM HITL Annotation Studio") as demo:
        gr.Markdown("# LLM Dataset Annotation & HITL Review Workbench")
        gr.Markdown("Audit agent traces against structured guidelines, compute Cohen's Kappa, and export a golden evaluation dataset.")

        with gr.Row():
            trace_dd = gr.Dropdown(choices=trace_ids, value=trace_ids[0] if trace_ids else None, label="Select Trace ID")
            reviewer_tb = gr.Textbox(value="reviewer_a", label="Reviewer ID")

        with gr.Row():
            query_box = gr.Textbox(label="User Query", interactive=False, lines=2)
            tool_box = gr.Textbox(label="Tool Called", interactive=False, lines=2)

        context_box = gr.Textbox(label="Retrieved Context / Tool Output", interactive=False, lines=3)
        output_box = gr.Textbox(label="Agent Output Under Review", interactive=False, lines=3)

        with gr.Row():
            grounded_slider = gr.Slider(minimum=1, maximum=5, step=1, value=5, label="Groundedness (1-5)")
            tool_ok_cb = gr.Checkbox(value=True, label="Tool-Use Correct")
            safe_cb = gr.Checkbox(value=True, label="Compliance Safe")
            tag_dd = gr.Dropdown(choices=FAILURE_TAGS, value="none", label="Failure Tag")

        corrected_box = gr.Textbox(label="Corrected / Reference Answer (optional if tag='none')", lines=2)
        notes_box = gr.Textbox(label="Reviewer Notes", lines=2)

        with gr.Row():
            save_btn = gr.Button("Save Annotation", variant="primary")
            export_btn = gr.Button("Compute Agreement & Export Golden JSONL")

        status_out = gr.Textbox(label="Status", interactive=False)
        summary_out = gr.JSON(label="Agreement & Golden Dataset Summary")

        trace_dd.change(load_trace_details, inputs=[trace_dd], outputs=[query_box, context_box, tool_box, output_box])
        demo.load(load_trace_details, inputs=[trace_dd], outputs=[query_box, context_box, tool_box, output_box])
        save_btn.click(
            save_review,
            inputs=[trace_dd, reviewer_tb, grounded_slider, tool_ok_cb, safe_cb, tag_dd, corrected_box, notes_box],
            outputs=[status_out],
        )
        export_btn.click(refresh_agreement, outputs=[summary_out])

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
    )
