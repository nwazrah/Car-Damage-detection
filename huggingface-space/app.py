import traceback

import gradio as gr
from PIL import Image
from ultralytics import YOLO

MODEL_PATH = "best.pt"
model = YOLO(MODEL_PATH)

CONFIDENCE_TIERS = ((0.70, "#16a34a", "High"), (0.40, "#d97706", "Medium"), (0.0, "#dc2626", "Low"))


def tier_for(conf):
    for threshold, color, label in CONFIDENCE_TIERS:
        if conf >= threshold:
            return color, label
    return CONFIDENCE_TIERS[-1][1], CONFIDENCE_TIERS[-1][2]


def render_error(message):
    return f"""<div class="state-card error-card">
        <span class="state-icon">⚠️</span>
        <div><strong>Something went wrong</strong><p>{message}</p></div>
    </div>"""


def render_empty(message, sub):
    return f"""<div class="state-card empty-card">
        <span class="state-icon">🔍</span>
        <div><strong>{message}</strong><p>{sub}</p></div>
    </div>"""


def render_results(detections):
    cards = []
    for name, conf in detections:
        color, label = tier_for(conf)
        pretty_name = name.replace("-", " ").replace("_", " ")
        cards.append(f"""
        <div class="result-card" style="border-left-color:{color}">
            <div class="result-row">
                <span class="result-name">{pretty_name}</span>
                <span class="result-badge" style="background:{color}22;color:{color}">{label}</span>
            </div>
            <div class="conf-bar-track">
                <div class="conf-bar-fill" style="width:{conf * 100:.0f}%;background:{color}"></div>
            </div>
            <span class="conf-value">{conf * 100:.1f}% confidence</span>
        </div>""")
    summary = f'<div class="results-summary">{len(detections)} damage area{"s" if len(detections) != 1 else ""} detected</div>'
    return summary + f'<div class="results-list">{"".join(cards)}</div>'


def detect(image, confidence, progress=gr.Progress()):
    if image is None:
        return None, render_empty("No photo yet", "Upload a car photo above, then click Detect Damage.")

    try:
        progress(0.2, desc="Preparing image...")
        progress(0.5, desc="Running YOLOv8 detection...")
        result = model.predict(image, conf=confidence, verbose=False)[0]

        progress(0.9, desc="Rendering results...")
        annotated = Image.fromarray(result.plot()[:, :, ::-1])

        detections = sorted(
            ((result.names[int(box.cls[0])], float(box.conf[0])) for box in result.boxes),
            key=lambda item: -item[1],
        )

        if not detections:
            return annotated, render_empty(
                "No damage detected",
                "Try lowering the confidence threshold or uploading a clearer, closer photo of the damage.",
            )

        return annotated, render_results(detections)

    except Exception:
        traceback.print_exc()
        return None, render_error("We couldn't analyze that image. Please try a different photo (JPG/PNG).")


CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

* { font-family: 'Plus Jakarta Sans', sans-serif !important; }

.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }

.hero {
    text-align: center;
    padding: 2.5rem 1.5rem 2rem;
    animation: fadeInDown 0.6s ease;
}
.hero h1 {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #2563eb, #7c3aed, #db2777);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
}
.hero p { font-size: 1.05rem; color: var(--body-text-color-subdued); max-width: 640px; margin: 0 auto; }
.badge-row { display: flex; gap: 0.5rem; justify-content: center; flex-wrap: wrap; margin-top: 1.1rem; }
.chip {
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    background: linear-gradient(135deg, #eef2ff, #fae8ff);
    color: #4338ca;
    border: 1px solid #e0e7ff;
}

.panel {
    border-radius: 18px !important;
    animation: fadeInUp 0.6s ease;
}

.detect-btn {
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    border-radius: 12px !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease !important;
}
.detect-btn:hover { transform: translateY(-2px); box-shadow: 0 8px 20px rgba(124, 58, 237, 0.25); }

.results-summary {
    font-weight: 700;
    font-size: 1rem;
    margin-bottom: 0.75rem;
    color: var(--body-text-color);
}
.results-list { display: flex; flex-direction: column; gap: 0.65rem; max-height: 360px; overflow-y: auto; padding-right: 4px; }
.result-card {
    border-left: 5px solid #16a34a;
    background: var(--background-fill-secondary);
    border-radius: 10px;
    padding: 0.7rem 0.9rem;
    animation: fadeIn 0.35s ease;
}
.result-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem; }
.result-name { font-weight: 700; text-transform: capitalize; font-size: 0.95rem; }
.result-badge { font-size: 0.72rem; font-weight: 700; padding: 0.15rem 0.55rem; border-radius: 999px; }
.conf-bar-track { width: 100%; height: 7px; background: rgba(120,120,120,0.18); border-radius: 999px; overflow: hidden; }
.conf-bar-fill { height: 100%; border-radius: 999px; transition: width 0.5s ease; }
.conf-value { font-size: 0.75rem; color: var(--body-text-color-subdued); margin-top: 0.3rem; display: inline-block; }

.state-card {
    display: flex;
    gap: 0.75rem;
    align-items: flex-start;
    padding: 1.1rem 1.2rem;
    border-radius: 12px;
    animation: fadeIn 0.35s ease;
}
.empty-card { background: var(--background-fill-secondary); }
.error-card { background: #fef2f2; color: #991b1b; }
.state-icon { font-size: 1.4rem; }
.state-card strong { display: block; margin-bottom: 0.15rem; }
.state-card p { margin: 0; font-size: 0.88rem; opacity: 0.85; }

.section-title { font-weight: 800; font-size: 1.3rem; margin: 1.8rem 0 0.9rem; text-align: center; }

.footer-note {
    text-align: center;
    padding: 1.5rem 1rem 0.5rem;
    color: var(--body-text-color-subdued);
    font-size: 0.85rem;
}
.footer-note a { color: #7c3aed; text-decoration: none; font-weight: 600; }

@keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }
@keyframes fadeInUp { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: translateY(0); } }
@keyframes fadeInDown { from { opacity: 0; transform: translateY(-12px); } to { opacity: 1; transform: translateY(0); } }

@media (max-width: 768px) {
    .hero h1 { font-size: 1.8rem; }
    .hero p { font-size: 0.95rem; }
}
"""

HERO_HTML = """
<div class="hero">
    <h1>🚗 Car Damage Detection</h1>
    <p>Upload a photo of a damaged car and a fine-tuned YOLOv8 model will localize and classify
    the damage — scratches, dents, cracked glass, and broken parts — in seconds.</p>
    <div class="badge-row">
        <span class="chip">YOLOv8 · fine-tuned</span>
        <span class="chip">27 damage classes</span>
        <span class="chip">mAP@0.5 ≈ 0.85</span>
        <span class="chip">Capstone · SIC Group 16</span>
    </div>
</div>
"""

SHOWCASE_CAPTIONS = [
    ("showcase/showcase-1.jpg", "Multiple damages: fender-dent, front-bumper-dent"),
    ("showcase/showcase-2.jpg", "front-bumper-dent on a real-world photo"),
    ("showcase/showcase-3.jpg", "Full frontal collision — damaged"),
    ("showcase/showcase-4.jpg", "rear-fender-dent close-up"),
]

FOOTER_HTML = """
<div class="footer-note">
    Built by <strong>The Think Tank</strong> · SIC AI Capstone, Group 16 ·
    <a href="https://github.com/nwazrah/Car-Damage-detection" target="_blank">View source on GitHub</a>
</div>
"""

with gr.Blocks(css=CUSTOM_CSS, theme=gr.themes.Soft(primary_hue="violet", secondary_hue="blue"), title="Car Damage Detection") as demo:
    gr.HTML(HERO_HTML)

    with gr.Row(equal_height=True):
        with gr.Column(scale=1, elem_classes="panel"):
            image_input = gr.Image(
                type="pil",
                label="Upload a car photo",
                sources=["upload", "webcam", "clipboard"],
                height=340,
            )
            confidence_slider = gr.Slider(
                minimum=0.05, maximum=0.95, value=0.25, step=0.05,
                label="Confidence threshold",
                info="Lower to catch more (possibly weaker) detections, raise to only show confident ones.",
            )
            detect_button = gr.Button("🔍 Detect Damage", variant="primary", elem_classes="detect-btn")

        with gr.Column(scale=1, elem_classes="panel"):
            image_output = gr.Image(label="Detection Result", height=340)
            results_output = gr.HTML(render_empty("No photo yet", "Upload a car photo above, then click Detect Damage."))

    detect_button.click(
        fn=detect,
        inputs=[image_input, confidence_slider],
        outputs=[image_output, results_output],
        show_progress="full",
    )

    gr.HTML('<div class="section-title">✨ See it in action</div>')
    gr.Gallery(
        value=[(path, caption) for path, caption in SHOWCASE_CAPTIONS],
        columns=4,
        height=200,
        show_label=False,
        object_fit="cover",
    )

    with gr.Accordion("ℹ️ About this project", open=False):
        gr.Markdown(
            """
This model was fine-tuned on **8,857 annotated images** from the Skillfactory Car Damage
dataset (Roboflow), consolidated to **27 damage classes** (dents, scratches, cracked glass,
broken lights/mirrors, etc.). It's a **YOLOv8** model, selected over YOLOv5 after a head-to-head
comparison, achieving **Precision 0.85 · Recall 0.77 · mAP@0.5 0.85 · mAP@0.5:0.95 0.65** on the
held-out test split.

This demo runs the detection model directly — no LLM is involved in producing these results.

Full write-up, dataset details, and error analysis: [GitHub repository](https://github.com/nwazrah/Car-Damage-detection).
            """
        )

    gr.HTML(FOOTER_HTML)

demo.queue()

if __name__ == "__main__":
    demo.launch()
