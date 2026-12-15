"""Análisis de píxeles con un modelo gratuito de Hugging Face (se ejecuta en tu PC)."""
import os
import re
import threading

from PIL import Image

MODEL_ID = os.getenv("MODEL_ID", "Atugil-Intelligence/Synas-Detect-1")
# Si el modelo devuelve etiquetas genéricas (LABEL_0 / LABEL_1), cuál significa "IA"
AI_LABEL = os.getenv("AI_LABEL", "LABEL_0")

AI_WORDS = {"ai", "fake", "generated", "artificial", "synthetic", "aigenerated"}
REAL_WORDS = {"real", "human", "authentic", "natural", "photo", "photograph"}

_pipe = None
_lock = threading.Lock()
load_error: str | None = None


def get_pipe():
    """Carga el modelo una sola vez (la primera vez lo descarga, ~1,2 GB)."""
    global _pipe, load_error
    with _lock:
        if _pipe is None and load_error is None:
            try:
                from transformers import pipeline
                _pipe = pipeline("image-classification", model=MODEL_ID)
            except Exception as e:  # sin internet, sin torch, modelo inexistente...
                load_error = f"{type(e).__name__}: {e}"
        return _pipe


def ai_probability(img: Image.Image) -> dict:
    pipe = get_pipe()
    if pipe is None:
        return {"error": f"No se pudo cargar el modelo {MODEL_ID}. {load_error}"}
    res = pipe(img.convert("RGB"), top_k=None)
    for r in res:
        label = r["label"]
        words = set(re.split(r"[^a-z]+", label.lower()))
        if words & AI_WORDS:
            return {"ai": float(r["score"]), "model": MODEL_ID, "raw": res}
        if words & REAL_WORDS:
            return {"ai": 1 - float(r["score"]), "model": MODEL_ID, "raw": res}
        if label == AI_LABEL:
            return {"ai": float(r["score"]), "model": MODEL_ID, "raw": res}
    return {"error": f"No reconozco las etiquetas del modelo: {[r['label'] for r in res]}. Ajusta AI_LABEL."}
