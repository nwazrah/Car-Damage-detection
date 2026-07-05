---
title: Car Damage Detection
emoji: 🚗
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: "5.44.0"
app_file: app.py
python_version: "3.10"
pinned: false
license: mit
---

# Car Damage Detection

Upload a photo of a damaged car and a fine-tuned **YOLOv8** model detects and classifies the
damage (dents, scratches, cracked glass, broken lights/mirrors — 27 classes total).

Detection only — no LLM in the inference path. Full project write-up and training details:
[GitHub repository](https://github.com/nwazrah/Car-Damage-detection).
