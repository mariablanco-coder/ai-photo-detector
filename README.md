# AI Photo Detector for Warranty Claims

*[Versión en español](README.es.md)*

A local, free tool that detects **AI-generated or AI-edited photos** in warranty claims.

**The problem:** some customers claim a refund by sending a photo of a damaged product and then a photo of it "destroyed". With tools like ChatGPT or Gemini, it is easy to fake the destruction photo, get the refund and keep the product.

**The solution:** a FastAPI app and a batch script that combine several independent signals and give each claim a **high / medium / low risk** score, with clear reasons that a non-technical team can understand.

Everything runs on your own computer: no photos are sent to external services.

## How it works

Each photo is analysed in layers:

| Check | Technique | What it catches |
|---|---|---|
| **Metadata** | C2PA Content Credentials, IPTC `digitalSourceType`, EXIF, generator parameters (Stable Diffusion, ComfyUI, Midjourney…) | Images that declare they were made or edited with AI |
| **Pixels** | Open Hugging Face image-classification model | AI probability when there is no metadata (informative only) |
| **Before / after geometry** | SIFT keypoints + RANSAC homography | An "after" photo that is the same scene retouched, even if resized or redrawn |
| **Did the item move?** | Item/background segmentation (rembg U²-Net or OpenCV GrabCut) + background-only homography | To destroy an item you must pick it up, so it can't stay in exactly the same place relative to the background |
| **Pixel-level edits** | Block-wise normalized cross-correlation after alignment | "After" photos edited directly on top of the "before" (inpainting) |
| **Reused photos** | Perceptual hash (pHash, also mirrored) stored in SQLite | The same photo reused across different claims, even recompressed or flipped |
| **Consistency** | EXIF dates and device | "After" photo dated before the "before", or taken with a different device |

The result includes a **visual map** that highlights identical areas, changed areas and the keypoints that did not move.

## Two ways to use it

- **Web app** (`app.py` + `static/index.html`): drag and drop a single photo, or a before/after pair for a claim.
- **Batch mode** (`batch.py`): analyses a folder with one subfolder per claim, only processes new or changed claims, and writes an Excel report sorted by risk. Designed to run every hour as a scheduled task.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app:app --port 8010
```

Open http://127.0.0.1:8010. The first run downloads the pixel model (~1.2 GB).

Batch mode:

```bash
python batch.py "path/to/Claims"
```

Optional, for better item segmentation: `pip install rembg onnxruntime`.

## Tech stack

Python · FastAPI · OpenCV · Pillow · NumPy · Hugging Face Transformers · PyTorch · SQLite · openpyxl

## Limitations

- No pixel-based detector is 100% reliable, so the pixel score is shown as information and does not count towards the risk.
- Metadata can be removed or faked. Photos sent through WhatsApp, Teams or email usually lose it.
- Invisible watermarks (e.g. Google SynthID) are not read.
- Thresholds (top of `compare.py`) should be tuned with real cases.

## Status

Built for a real after-sales team and currently in a pilot phase. Next step: an evaluation set of labelled claims to measure precision and false-positive rate.

> Note: the user interface and messages are in Spanish.
