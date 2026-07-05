# 🚗 Car Damage Detection using AI

**AI Course Capstone Project — Samsung Innovation Campus (SIC)**
**Team: The Think Tank | Group 16**

A hybrid computer-vision + LLM system that detects and classifies car damage from a photo (scratches, dents, broken parts) using a fine-tuned **YOLOv8** model, then sends the detections to a **generative AI model (Gemini API)** to produce an approximate repair cost estimate.

<p align="center">
  <a href="https://huggingface.co/spaces/nawaf11570/car-damage-detection">
    <img alt="Live Demo" src="https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Hugging%20Face%20Spaces-blue?style=for-the-badge">
  </a>
</p>

![Sample detection](SIC_PROJECT_16/Evaluation%2BErrorAnalysis(wareef)/YOLO8/Baseline%20Model/test/PredictingOutsideDataset/IMG1.jpg)

---

## Table of Contents

- [Live Demo](#live-demo)
- [Overview](#overview)
- [Sample Detections](#sample-detections)
- [System Architecture](#system-architecture)
- [Dataset](#dataset)
- [Model Training](#model-training)
- [Results](#results)
- [Error Analysis](#error-analysis)
- [LLM Cost Estimation](#llm-cost-estimation)
- [Repository Structure](#repository-structure)
- [Team & Roles](#team--roles)
- [Future Improvements](#future-improvements)

---

## Live Demo

**🤗 [Try it live on Hugging Face Spaces →](https://huggingface.co/spaces/nawaf11570/car-damage-detection)**

Upload a photo of a damaged car and get instant bounding-box detections with per-class confidence scores — running the real YOLOv8 model directly (no LLM in this path, so it's fast, free, and has no external API dependency).

<!-- TODO: add a screenshot or short GIF of the Space UI here, e.g.:
![Demo screenshot](docs/demo-screenshot.png)
-->

**Run the same demo locally:**

```bash
git clone https://github.com/nwazrah/Car-Damage-detection.git
cd Car-Damage-detection/huggingface-space
pip install -r requirements.txt
python app.py
```

Then open the local URL Gradio prints (default `http://127.0.0.1:7860`).

> The full **LLM cost-estimation** step (Gemini/ChatGPT API, see [LLM Cost Estimation](#llm-cost-estimation)) requires your own API key and isn't part of the public demo — the demo focuses on detection only, so anyone can use it with zero setup or cost.

---

## Overview

This project combines computer vision and large language models (LLMs) to create an intelligent car damage assessment system. Using the **Roboflow / Skillfactory Car Damage dataset**, we fine-tuned a YOLO model to detect and classify damage, then pass the results to **ChatGPT/Gemini API** to generate approximate repair cost ranges based on damage type, car make, and model year.

This hybrid system provides both visual detection and contextual cost estimation — useful for **insurance companies, repair shops, and second-hand vehicle evaluations**.

| | |
|---|---|
| **Goal** | Detect specific car damage types from images and estimate repair costs via LLM |
| **Dataset** | 8,857 annotated images, Roboflow, YOLO format, consolidated to 27 classes |
| **Models compared** | YOLOv5 vs YOLOv8 |
| **Chosen model** | YOLOv8 (baseline) — mAP@0.5 ≈ 0.85 on the test set |
| **Cost estimation** | Gemini API, structured JSON prompt (budget repair vs. standard/replace-parts repair) |

---

## Sample Detections

Real-world (out-of-dataset) images run through the trained YOLOv8 model:

<table>
<tr>
<td><img src="SIC_PROJECT_16/Evaluation%2BErrorAnalysis(wareef)/YOLO8/Baseline%20Model/test/PredictingOutsideDataset/IMG1.jpg" width="440"/></td>
<td><img src="SIC_PROJECT_16/Evaluation%2BErrorAnalysis(wareef)/YOLO8/Baseline%20Model/test/PredictingOutsideDataset/IMG3.jpg" width="440"/></td>
</tr>
<tr>
<td align="center"><sub>Multiple damages detected: fender-dent, front-bumper-dent</sub></td>
<td align="center"><sub>front-bumper-dent on an unseen stock photo</sub></td>
</tr>
</table>

Predictions on the held-out test split:

<table>
<tr>
<td><img src="SIC_PROJECT_16/model%20selection%2Benvironment%20setup(farah)/selection-setup/predict_final2/952_jpeg_jpg.rf.1424b19a3981993f3dbf3ef659d531b6.jpg" width="440"/></td>
<td><img src="SIC_PROJECT_16/model%20selection%2Benvironment%20setup(farah)/selection-setup/predict_final2/car_fender-34-_jpg.rf.c879137c25f5b37e65df08d8173695f7.jpg" width="440"/></td>
</tr>
<tr>
<td align="center"><sub>damaged (0.49) — full frontal collision</sub></td>
<td align="center"><sub>rear-fender-dent (0.33) — augmented test sample</sub></td>
</tr>
</table>

### YOLOv5 vs YOLOv8 — Same Image

| YOLOv5 | YOLOv8 |
|---|---|
| ![YOLOv5 sample](SIC_PROJECT_16/model%20selection%2Benvironment%20setup(farah)/y5%20-%20y8%20samples/y5_sample_02.jpg) | ![YOLOv8 sample](SIC_PROJECT_16/model%20selection%2Benvironment%20setup(farah)/y5%20-%20y8%20samples/y8_sample.jpg) |
| Detected 1 damage, lower confidence | Detected 3 damages, higher accuracy & confidence |

---

## System Architecture

```mermaid
flowchart TD
    A[Dataset Collection<br/>images, labels, YAML] --> B[Data Preprocessing<br/>resize, normalize, augmentation]
    B --> C[Training & Fine-Tuning<br/>YOLOv8s.pt → best.pt, last.pt]
    C --> D[Evaluation<br/>Precision, Recall, mAP@0.5, mAP@0.5:0.95]
    D --> E[Cost Estimation<br/>Gemini API: detected parts + car model/year]
    E --> F[Report<br/>image with boxes, JSON cost output, summary text]
```

**Workflow:** Data preprocessing → Model training & tuning → Evaluation → LLM integration → Documentation

---

## Dataset

- **Source:** Skillfactory Car Damage dataset (v1), Roboflow — 8,857 annotated images, YOLO format
- **Original classes:** 31 (e.g. `headlight-damage`, `bonnet-dent`, `scratch`, `damaged-door`), later consolidated to **27 classes** after merging overlapping categories
- **Split:** 70% train / 20% validation / 10% test

### Preprocessing

The raw dataset had severe class imbalance — from 1–3 images in categories like `Major-Rear-Bumper-Dent`, up to 1,500+ images in the generic `damaged` class. Steps taken:

1. Verified YOLO-format labels; created empty `.txt` files for missing annotations, fixed inconsistent/orphan labels
2. Merged overlapping/similar categories (31 → 27 classes)
3. Rebalanced classes: **downsampled** overrepresented categories, **augmented** minority categories (flipping, affine transforms, color adjustment, blur, weather effects)
4. Re-split into stratified 70/20/10 train/val/test

![Label distribution](SIC_PROJECT_16/model%20selection%2Benvironment%20setup(farah)/selection-setup/(10epoches)train_50/labels.jpg)

![Training batch sample](SIC_PROJECT_16/model%20selection%2Benvironment%20setup(farah)/selection-setup/(10epoches)train_50/train_batch0.jpg)

**Final class list (27):** `Front-Windscreen-Damage`, `Headlight-Damage`, `Rear-windscreen-Damage`, `RunningBoard-Dent`, `Sidemirror-Damage`, `Signlight-Damage`, `Taillight-Damage`, `bonnet-dent`, `damaged`, `damaged-door`, `damaged-front-bumper`, `damaged-hood`, `damaged-rear-bumper`, `damaged-rear-window`, `damaged-trunk`, `damaged-window`, `damaged-windscreen`, `dent`, `dent-or-scratch`, `doorouter-dent`, `fender-dent`, `front-bumper-dent`, `pillar-dent`, `quaterpanel-dent`, `rear-bumper-dent`, `roof-dent`, `scratch`

---

## Model Training

Both models were trained with the same parameters for a fair comparison:

- **Image size:** 640 · **Batch size:** 16 · **Epochs:** 50
- **YOLOv5:** trained from scratch (epochs 1–50)
- **YOLOv8:** trained 10 epochs as a trial, then resumed to 50
- **GPU:** NVIDIA RTX 3050 Laptop GPU (CUDA verified)
- Dependencies: `torch`, `torchvision`, `ultralytics`, `numpy`, `matplotlib`

### YOLOv5 vs YOLOv8 (validation)

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| YOLOv5 | 0.578 | 0.591 | 0.606 | 0.364 |
| YOLOv8 | 0.657 | 0.583 | 0.629 | 0.429 |

**Conclusion:** YOLOv8 achieved faster stabilization, higher mAP, and a smaller model file → selected as the primary model.

### Baseline vs Fine-Tuned (YOLOv8)

| Stage | Recall | Precision | mAP@0.5 | mAP@0.5:0.95 | LR0 | Epochs | Patience |
|---|---|---|---|---|---|---|---|
| Baseline (`last.pt`) | 0.75 | 0.56 | 0.62 | 0.44 | 0.01 | 50 | – |
| Fine-tuned | 0.69 | 0.59 | 0.64 | 0.44 | 0.001 | 50 | 20 |

Fine-tuning on validation showed signs of overfitting/class-imbalance sensitivity, so the **baseline model** was carried forward to the test stage.

**Training command:**
```bash
yolo train data=car_damage.yaml model=yolov8s.pt epochs=50 imgsz=640 batch=16 device=0 name=car_y8s_exp
```

---

## Results

### Final test results (chosen model: YOLOv8 baseline)

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| **YOLOv8 (baseline)** | **0.85** | **0.77** | **0.84** | **0.65** |
| YOLOv5 (baseline) | 0.73 | 0.73 | 0.78 | 0.50 |
| YOLOv8 (fine-tuned) | 0.716 | 0.570 | 0.615 | 0.458 |

High precision with solid recall indicates few false alarms and good coverage; `mAP@0.5:0.95` shows consistent localization across stricter IoU thresholds.

<table>
<tr>
<td><img src="SIC_PROJECT_16/Evaluation%2BErrorAnalysis(wareef)/YOLO8/Baseline%20Model/validation/Files/plots/PR_curve.png" width="440"/></td>
<td><img src="SIC_PROJECT_16/Evaluation%2BErrorAnalysis(wareef)/YOLO8/Baseline%20Model/validation/Files/plots/F1_curve.png" width="440"/></td>
</tr>
<tr>
<td align="center"><sub>Precision–Recall curve</sub></td>
<td align="center"><sub>F1–Confidence curve</sub></td>
</tr>
</table>

![Confusion matrix (normalized)](SIC_PROJECT_16/Evaluation%2BErrorAnalysis(wareef)/YOLO8/Baseline%20Model/validation/Files/plots/confusion_matrix_normalized.png)

### Per-class performance (test)

**Top-5 AP@0.5:0.95:** `pillar-dent` (0.93), `rear-windscreen-damage` (0.88), `front-windscreen-damage` (0.86), `signlight-damage` (0.85), `roof-dent` (0.82) — clear shapes and strong visual cues (cracks, edges, rigid geometry).

**Bottom-5 AP@0.5:0.95:** `headlight-damage` (0.59), `fender-dent` (0.57), `damaged-rear-window` (0.50), `damaged` (0.46), `dent-or-scratch` (0.38) — either too generic, too subtle/texture-based, or highly reflective/variable.

---

## Error Analysis

Most predictions fall on the confusion-matrix diagonal (correct class). The dominant error pattern is **specific → generic**, where fine-grained classes get collapsed into the catch-all `damaged` label:

- `Headlight-Damage` → `damaged`
- `damaged-windscreen` → `damaged`
- `dent-or-scratch` → `damaged`

<img src="SIC_PROJECT_16/Evaluation%2BErrorAnalysis(wareef)/YOLO8/Baseline%20Model/test/top_confusions_examples%20(1)/dent-or-scratch__as__damaged/1166_jpeg_jpg.rf.f36caba351ec54e0e201b7078895f860.jpg" width="440"/>

<sub>Example of `dent-or-scratch` mis-classified as the generic `damaged` class</sub>

**Reason:** the catch-all `damaged` class has overlapping visual cues and far more training examples; reflective glass and thin scratches are inherently harder to localize.

**Mitigation:** rebalance data toward specific classes, add targeted augmentations (glare/contrast, small-object crops), and prefer the specific label over `damaged` when both apply.

---

## LLM Cost Estimation

After YOLOv8 detects damage, the results are formatted and sent to the **Gemini API** as a structured prompt:

```python
prompt = f"""
Analyze the following car damage and provide a detailed cost estimation.
Car Details:
- Model: {car_model}
- Year: {car_year}

Detected Damage/Parts from YOLO scan:
- {damage_description}

Your response must be a valid JSON object. Follow this exact structure,
including descriptions and cost ranges:

{{
  "cost_estimation": {{
    "cheap_way": {{
      "description": "A brief explanation of the budget-friendly repair method.",
      "min_cost": <number>,
      "max_cost": <number>
    }},
    "replace_parts": {{
      "description": "A brief explanation of the standard repair method involving new parts.",
      "min_cost": <number>,
      "max_cost": <number>
    }}
  }}
}}

Do not include any text or markdown formatting outside of the JSON object.
"""
```

The LLM returns **two repair options** — a budget repair and a standard (replace-parts) repair — each with a description and estimated cost range, making the output practical for insurance evaluations, repair shop assessments, and second-hand vehicle pricing.

---

## Repository Structure

```
SIC_Project_Group16/
├── SIC_PROJECT_16/
│   ├── Preprocessing(Nawaf)/                     # Dataset cleaning, YOLO preprocessing, augmentation
│   ├── model selection+environment setup(farah)/ # YOLOv5 vs YOLOv8 setup, training pipeline, weights
│   │   └── selection-setup/
│   │       ├── car_damage.yaml                   # Dataset config (27 classes)
│   │       ├── train_yolov8.py
│   │       ├── infer_to_json.py                  # Inference → JSON export
│   │       ├── weights/ (best.pt, last.pt)
│   │       └── predict_final2/                   # Prediction samples
│   ├── Evaluation+ErrorAnalysis(wareef)/         # mAP/precision/recall, confusion matrices, error analysis
│   │   ├── YOLO5/, YOLO8/ (Baseline Model, Tuned Model)
│   │   └── EvaluationAndErrorAnalysis.pdf
│   ├── Cost estimation(Abdulrahman)/             # Gemini/ChatGPT API cost estimation notebook
│   └── Reports(Mohammed)/                        # Documentation
└── SIC_Project_Group16/
    ├── Final_Report_Group16.pdf                  # Full capstone report
    └── codes/                                    # Evaluation & preprocessing scripts/notebooks
```

---

## Team & Roles

**Team: The Think Tank**

| Member | Role |
|---|---|
| Nawaf Alwazrah | Dataset collection, cleaning, YOLO preprocessing (resize, normalize, augmentation) |
| Farah Alharbi | Model selection (YOLOv5 vs YOLOv8), environment setup, training pipeline |
| Munirah Almazroa | Training & fine-tuning (experiments, hyperparameter tuning) |
| Wareef Alolayan | Model evaluation (mAP, precision, recall) + error analysis |
| Abdulrahman Alamro | LLM integration (ChatGPT/Gemini API) for cost estimation |
| Mohammed Alharthi | Documentation support (Goal, Abstract, Expected Outcome) |

---

## Future Improvements

- **Expand the dataset** with more diverse, real-world damage images to reduce reliance on the generic `damaged` class
- **Transfer learning** with additional pretrained checkpoints for higher accuracy or faster training
- **Deployment optimization** for low-resource environments (e.g. mobile devices)
- **Advanced augmentation** (random cropping, zooming, brightness adjustment) to improve generalization on reflective/small-object damage

---

<sub>Based on the Final Report and Evaluation & Error Analysis documents produced for this capstone (Samsung Innovation Campus, AI Course).</sub>
