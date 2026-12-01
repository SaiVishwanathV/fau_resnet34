"""Simple browser page: upload a CT slice, pick a model, see the segmentation."""
from __future__ import annotations

import numpy as np

from app.api.schemas import DISCLAIMER
from app.inference.postprocessing import overlay
from app.inference.predictor import Predictor

LEGEND = "**Colors:** 🟦 kidney &nbsp; 🟨 tumor &nbsp; 🟥 cyst"
UPLOAD_HELP = (
    "Upload **one 2D axial CT slice** as a PNG or JPG that is already windowed to the "
    "soft-tissue range (about -100 to 300 HU), like the training images. Photos, other CT "
    "windows and non-kidney slices will give unreliable results."
)


def _to_gray(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image)
    if values.ndim == 3:
        weights = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        values = values[..., :3].astype(np.float32) @ weights
    values = values.astype(np.float32)
    if values.max() <= 1.5:  # float image already in 0..1
        values = values * 255.0
    return np.clip(values, 0, 255).astype(np.uint8)


def _table(stats: dict) -> str:
    rows = ["| Class | Found | Pixels | % of slice |", "|---|---|---|---|"]
    for name, s in stats.items():
        rows.append(f"| {name.capitalize()} | {'yes' if s['found'] else 'no'} | {s['pixels']} | {s['percent_of_slice']} |")
    return "\n".join(rows)


def build_ui(predictor: Predictor):
    import gradio as gr  # imported here so the API and tests work without gradio

    def run(image, model_name):
        if not predictor.available:
            return None, "⚠️ No model is loaded. Put the weights in `app/model/weights/` and restart."
        if image is None:
            return None, "Please upload a CT slice first."
        try:
            result = predictor.predict_array(_to_gray(image), model_name)
        except ValueError as error:
            return None, f"⚠️ {error}"
        summary = (
            f"**Model:** `{result.model_name}` &nbsp;|&nbsp; **Time:** {result.seconds:.2f} s\n\n"
            + _table(result.stats)
            + f"\n\n*{DISCLAIMER}*"
        )
        return overlay(result.image, result.pred), summary

    with gr.Blocks(title="FAU-Net: kidney, tumor and cyst segmentation") as demo:
        gr.Markdown("# Kidney, tumor and cyst segmentation on a CT slice")
        gr.Markdown(f"{LEGEND}\n\n{UPLOAD_HELP}")
        model = gr.Dropdown(
            choices=predictor.models,
            value=predictor.default_model,
            label="Model (full_cos is the main FAU-Net; the others are ablation variants)",
        )
        with gr.Row():
            inp = gr.Image(label="Upload CT slice (PNG/JPG)", type="numpy", height=420)
            out = gr.Image(label="Segmentation", interactive=False, height=420)
        button = gr.Button("Segment", variant="primary")
        summary = gr.Markdown()
        gr.Markdown(f"*{DISCLAIMER}*")
        button.click(run, [inp, model], [out, summary])
    return demo
