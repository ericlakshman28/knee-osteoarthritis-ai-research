---
title: Knee OA KL Grading
emoji: 🦴
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
---

# Knee Osteoarthritis KL Grading — research prototype

MSc research prototype. Grades a single knee radiograph on the Kellgren–Lawrence scale with:

- the original ten-network ensemble (5 × ConvNeXt-Tiny, 5 × EfficientNetV2-S) and its ordinal decoder
- Grad-CAM heatmaps averaged over the ten networks
- a reliability traffic light (90% conformal prediction set, temperature-scaled confidence)
- an unfamiliar-image check (resolution, aspect ratio, colour, exposure, brightness, model uncertainty)
- site calibration from 30–400 labelled local images (grade boundaries and prediction-set threshold)
- a downloadable one-page PDF report

**Not a medical device. Not for diagnosis or treatment.**
