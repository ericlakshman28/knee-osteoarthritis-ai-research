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

## Version 2 (non-specialist mode)

- **Knee check:** a zero-shot CLIP model rejects images that are not a knee X-ray (for example head or chest X-rays,
  photos, documents) before any grade is shown. Thresholds: `KNEE_GATE_MIN` (default 0.5, reject below) and
  `KNEE_GATE_WARN` (default 0.75, warn below), set as Space variables.
- **Plain-English result card** with a colour scale, the plausible grades and a confidence statement in words.
- **AI assistant:** a generative model (default `Qwen/Qwen2.5-7B-Instruct`, change with the `LLM_MODEL` variable) writes the
  explanation and answers questions, using only the numbers on screen. Add a Hugging Face token as the Space secret
  `HF_TOKEN` to enable it; without it the app uses pre-written explanations.
- Technical outputs (probabilities, prediction set, image checks, PDF report) are under *Technical details*.
