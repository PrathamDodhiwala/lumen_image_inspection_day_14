# LUMEN — Computer Vision Quality Inspection Studio

[![Watch the demo](media/poster.jpg)](media/demo.mp4)

▶ **[Watch the demo video](media/demo.mp4)**


**Day 14 of the 60-Day End-of-Year Project Marathon**

An offline Streamlit image-inspection studio with a graphite/amber visual design, high-contrast controls, image preview, grayscale and gradient views, RGB histograms, heuristic inspection flags, and downloadable reports.

## Features
- Upload JPG/JPEG/PNG images, or use a built-in synthetic optical test chart.
- Mean grayscale brightness and global contrast.
- Horizontal/vertical gradient-energy proxy for sharpness.
- Edge-density measurement with adjustable threshold.
- Dark/bright pixel fraction and heuristic flags.
- RGB and grayscale intensity histograms.
- Export JSON and CSV metrics and processed PNGs.

## Install and run (Windows PowerShell)
```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip --timeout 600 --retries 10
python -m pip install -r requirements.txt --no-cache-dir --timeout 600 --retries 10
streamlit run app.py
```

If activation is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` before activating.

**Keep the `.streamlit/config.toml` file** when copying the project. It sets the dark theme and readable widget text colours.

## Quick test
1. Open **Inspection Studio** with the built-in test chart.
2. Inspect metrics and findings.
3. Open **Pixel Laboratory** and review the image transformations and histograms.
4. Change the edge sensitivity slider and observe the edge-density metric.
5. Open **Report & Export** and download the JSON report and PNG images.
6. Optionally upload your own image.

## Technical notes
Luminance = `0.299R + 0.587G + 0.114B`.

Contrast is the standard deviation of grayscale values. Gradient energy uses mean squared neighbouring-pixel differences; edge density counts differences above a chosen threshold. Exposure fractions count pixels below 35 or above 220.

These metrics are **heuristics**, not calibrated defect scores. Texture, sensor noise, image scale, and subject content can influence results. The application uses no pretrained machine learning model or API.
