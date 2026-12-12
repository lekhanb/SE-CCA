import os
import gradio as gr
import numpy as np
import pandas as pd
import torch

from ood_gate import MODEL_ARCH, SkinLesionClassifierWithOOD

# Ensure timm loads safely even in environments where optree._C is blocked
try:
    import optree._C  # noqa: F401
except (ImportError, OSError):
    import torch.utils._pytree as _pytree

    _pytree._cxx_pytree_dynamo_traceable = False

import timm

# 1. Load Checkpoint & Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.path.join("models", "best_convnext384_pt.pth")
OOD_STATS_PATH = os.path.join("models", "ood_stats.pt")
CACHE_DIR = r"C:\skin_cache_384"

checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
CLASSES = checkpoint["classes"]
IMG_SIZE = checkpoint.get("img_size", 288)

model = timm.create_model(
    MODEL_ARCH,
    pretrained=False,
    num_classes=len(CLASSES),
)
model.load_state_dict(checkpoint["model_state"])
model.to(device)
model.eval()

classifier_gate = SkinLesionClassifierWithOOD(
    ft_model=model,
    classes=CLASSES,
    img_size=IMG_SIZE,
    device=device,
    stats_path=OOD_STATS_PATH,
)

CLASS_DETAILS = {
    "AK": ("Actinic Keratosis", "Pre-malignant / High Risk — Dermatologist evaluation recommended"),
    "BCC": ("Basal Cell Carcinoma", "Malignant (Skin Cancer) — Prompt medical evaluation required"),
    "BKL": ("Benign Keratosis-like Lesion", "Benign (Non-cancerous)"),
    "DF": ("Dermatofibroma", "Benign (Non-cancerous)"),
    "MEL": ("Melanoma", "Malignant (Serious Skin Cancer) — Urgent medical evaluation required"),
    "NV": ("Melanocytic Nevus (Mole)", "Benign (Non-cancerous)"),
    "SCC": ("Squamous Cell Carcinoma", "Malignant (Skin Cancer) — Prompt medical evaluation required"),
    "VASC": ("Vascular Lesion", "Generally Benign (Monitor for changes)"),
}


def format_ood_rejection_message(reason: str, metrics: dict[str, float]) -> str:
    """Build a clear, user-facing Markdown warning when an image is rejected as OOD."""
    metric_parts = []
    if "gen_ccos" in metrics:
        metric_parts.append(f"Domain similarity: `{metrics['gen_ccos']:.2f}`")
    if "gen_cmaha" in metrics:
        metric_parts.append(f"Domain distance: `{metrics['gen_cmaha']:.1f}`")
    if "ft_vim" in metrics:
        metric_parts.append(f"Feature residual (ViM): `{metrics['ft_vim']:.1f}`")
    metrics_line = " | ".join(metric_parts)

    details_block = f"\n- **Gate Telemetry:** {metrics_line}" if metrics_line else ""
    return (
        "### ⚠️ Out-of-Distribution Image Rejected — Classification Blocked\n\n"
        "> **Error / Warning:** The uploaded image does **not** appear to be a close-up dermoscopic "
        "skin lesion image (it looks like a non-skin or irrelevant image such as a random object, face, "
        "landscape, screenshot, or blank image). To avoid forcing an unreliable diagnosis into the 8 lesion "
        "classes (**AK, BCC, BKL, DF, MEL, NV, SCC, VASC**), classification was halted.\n\n"
        f"- **Detection Reason:** {reason}{details_block}\n"
        "- **How to proceed:** Please upload a clear, close-up **dermoscopic** skin lesion photograph "
        "or select one of the verified test-set examples below."
    )


def predict_skin_lesion(image):
    if image is None:
        return (
            gr.update(value={}, visible=False),
            "Please upload a skin lesion image or click a test example below.",
        )

    result = classifier_gate.predict(image)
    if not result.is_in_distribution or result.probs is None:
        gr.Warning(
            "Non-skin or out-of-distribution image detected. "
            "Please upload a close-up dermoscopic skin lesion image."
        )
        return (
            gr.update(value={}, visible=False),
            format_ood_rejection_message(result.reason, result.metrics),
        )

    probs = result.probs
    confidences = {
        f"{code} — {CLASS_DETAILS[code][0]}": float(probs[i])
        for i, code in enumerate(CLASSES)
    }

    top_idx = int(np.argmax(probs))
    top_code = CLASSES[top_idx]
    top_name, risk_note = CLASS_DETAILS[top_code]

    summary = (
        f"### Top Prediction: {top_name} ({top_code}) — {probs[top_idx] * 100:.2f}%\n"
        f"**Classification Category:** {risk_note}\n\n"
        f"**Note:** This model is trained exclusively on close-up **dermoscopic** images (ISIC 2019). "
        f"Standard smartphone/wide-angle photos without dermoscopic magnification will produce unreliable predictions."
    )
    return gr.update(value=confidences, visible=True), summary


# Build 1 verified example per class from unseen test_labels.csv
examples_list = []
test_csv = os.path.join(CACHE_DIR, "test_labels.csv")
if os.path.exists(test_csv):
    try:
        with open(test_csv, "rb"):
            pass
    except PermissionError:
        test_csv = os.path.join("reports", "test_labels.csv")
else:
    test_csv = os.path.join("reports", "test_labels.csv")

if os.path.exists(test_csv):
    test_df = pd.read_csv(test_csv)
    for code in CLASSES:
        subset = test_df[test_df["diagnosis"] == code]
        if len(subset) > 0:
            sample_path = subset.iloc[0]["image_path"]
            if os.path.exists(sample_path):
                examples_list.append([sample_path])

interface = gr.Interface(
    fn=predict_skin_lesion,
    inputs=gr.Image(type="pil", label="Upload Close-Up Dermoscopic Lesion Image"),
    outputs=[
        gr.Label(num_top_classes=3, label="Top 3 Predicted Diagnoses", visible=False),
        gr.Markdown(label="Diagnostic Assessment"),
    ],
    examples=examples_list if examples_list else None,
    title="Skin Lesion Classification System (ConvNeXt-Small + 6× TTA + OOD Gate)",
    description=(
        "Upload a close-up dermoscopic skin lesion image (or click any unseen test-set example below: "
        "AK, BCC, BKL, DF, MEL, NV, SCC, VASC). Non-skin or out-of-distribution images (objects, faces, "
        "landscapes, screenshots) are automatically rejected by the OOD safety gate."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    interface.launch()
