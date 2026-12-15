"""Detector de fotos con IA — metadatos + análisis de píxeles, todo en local y gratis.

Arranque:  uvicorn app:app --reload --port 8010   →   http://127.0.0.1:8010
"""
import io
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from starlette.concurrency import run_in_threadpool

from datetime import datetime

import history
from compare import compare
from metadata import evaluate, extract, metadata_rows
from pixels import MODEL_ID, ai_probability, get_pipe

MAX_BYTES = 25 * 1024 * 1024
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_app):
    # Precarga el modelo en segundo plano para que la primera foto no tarde tanto
    threading.Thread(target=get_pipe, daemon=True).start()
    yield


app = FastAPI(title="Detector de fotos con IA", lifespan=lifespan)


def combine(ev: list[dict], p: float | None) -> dict:
    has = lambda k: any(e["k"] == k for e in ev)  # noqa: E731
    if has("ia"):
        return {"cls": "ai", "title": "IA detectada", "text": "Los metadatos indican que la imagen se generó con IA."}
    if has("edit"):
        return {"cls": "edit", "title": "Editada con IA", "text": "Es una imagen con partes generadas o modificadas con IA."}
    if p is None:
        if has("ia2"):
            return {"cls": "ai2", "title": "Probablemente IA", "text": "Hay rastros de herramientas de IA en los metadatos."}
        if has("cam"):
            return {"cls": "cam", "title": "Sin rastros de IA", "text": "Tiene datos de cámara real (se pueden falsificar)."}
        return {"cls": "unk", "title": "No concluyente", "text": "Sin metadatos útiles y sin análisis de píxeles."}
    if p >= 0.85 or (has("ia2") and p >= 0.6):
        return {"cls": "ai2", "title": "Probablemente IA", "text": "El análisis de píxeles apunta con fuerza a una imagen generada."}
    if p >= 0.6:
        return {"cls": "maybe", "title": "Posible IA", "text": "El modelo se inclina hacia IA, pero sin seguridad. Revísala a mano."}
    if p <= 0.25:
        if has("cam"):
            return {"cls": "cam", "title": "Parece real", "text": "Píxeles y datos de cámara apuntan a una foto real."}
        return {"cls": "cam", "title": "Probablemente real", "text": "El modelo no ve señales claras de IA (no es una garantía)."}
    return {"cls": "unk", "title": "No concluyente", "text": "El modelo duda. Ni los metadatos ni los píxeles permiten decidir."}


@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    from pixels import _pipe, load_error
    return {"model": MODEL_ID, "loaded": _pipe is not None, "error": load_error}


async def _read(file: UploadFile) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(400, f"Archivo vacío: {file.filename}")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"La imagen supera 25 MB: {file.filename}")
    return data


@app.post("/analyze")
async def analyze(file: UploadFile = File(...), claim: str = Form("")):
    r = await _analyze_bytes(await _read(file), file.filename, claim)
    _save(r, claim, "single")
    return _public(r)


def _save(r: dict, claim: str, role: str):
    if r.get("_fp"):
        history.save(r["_fp"], claim, role, r["name"])


async def _analyze_bytes(data: bytes, filename: str, claim: str = "") -> dict:
    meta = extract(data)
    ev = evaluate(meta)

    fp, dups = None, []
    try:
        fp = history.fingerprint(data, Image.open(io.BytesIO(data)))
        dups = history.find_duplicates(fp, claim)
    except Exception:
        pass
    for d in dups:
        ev.insert(0, {"k": "dup", "t": history.describe(d)})

    pixels = None
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        pixels = await run_in_threadpool(ai_probability, img)
    except Exception as e:
        pixels = {"error": f"No se pudo leer la imagen para el análisis de píxeles ({type(e).__name__})"}

    p = pixels.get("ai") if pixels else None
    return {
        "_meta": meta,
        "_fp": fp,
        "name": filename,
        "duplicates": dups,
        "size": len(data),
        "format": meta["format"],
        "width": meta["width"],
        "height": meta["height"],
        "verdict": combine(ev, p),
        "evidence": ev,
        "pixels": {k: v for k, v in (pixels or {}).items() if k != "raw"},
        "rows": metadata_rows(meta),
    }


def _public(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def _date(meta: dict):
    v = meta["exif"].get("Fecha original") or meta["exif"].get("Fecha")
    try:
        return datetime.strptime(str(v)[:19], "%Y:%m:%d %H:%M:%S")
    except (TypeError, ValueError):
        return None


def _gap(seconds: float) -> str:
    m = seconds / 60
    if m < 60:
        return f"{round(m)} min"
    if m < 48 * 60:
        return f"{m / 60:.1f} h"
    return f"{round(m / 1440)} días"


def warranty_risk(b: dict, a: dict, sim: dict | None) -> dict:
    reasons = []  # (nivel, texto) — nivel: alto / medio / ok / info

    for label, r in (("antes", b), ("después", a)):
        for d in r.get("duplicates", []):
            if d["claim"]:
                reasons.append(("alto", f"La foto del {label} ya apareció antes. {history.describe(d)}"))
            else:  # coincide con un análisis sin nº de reclamación: casi siempre una prueba anterior
                reasons.append(("info", f"La foto del {label} ya se analizó antes sin nº de reclamación "
                                        f"(probablemente una prueba). {history.describe(d)}"))
        if any(e["k"] == "ia" for e in r["evidence"]):
            reasons.append(("alto", f"Los metadatos de la foto del {label} declaran que se hizo con IA"))
        elif any(e["k"] == "edit" for e in r["evidence"]):
            reasons.append(("alto", f"Los metadatos de la foto del {label} declaran una edición con IA"))

    # El modelo de píxeles da falsos positivos y negativos: se muestra como información, no cuenta en el riesgo
    pa, pb = a["pixels"].get("ai"), b["pixels"].get("ai")
    if pa is not None or pb is not None:
        parts = [f"{lbl} {round(p * 100)} %" for lbl, p in (("antes", pb), ("después", pa)) if p is not None]
        reasons.append(("info", "Análisis de píxeles (orientativo, no cuenta en el riesgo): IA " + " · ".join(parts)))

    if sim:
        level = {"same": "alto", "derived": "alto", "regenerated": "alto", "item_static": "alto",
                 "item_rigid": "medio", "item_moved": "ok", "similar": "medio", "different": "ok", "unknown": "info"}[sim["kind"]]
        reasons.append((level, sim["text"]))

    mb, ma = b["_meta"]["exif"], a["_meta"]["exif"]
    dev_b = " ".join(str(x) for x in (mb.get("Marca"), mb.get("Modelo")) if x)
    dev_a = " ".join(str(x) for x in (ma.get("Marca"), ma.get("Modelo")) if x)
    if dev_b and dev_a:
        if dev_b.lower() == dev_a.lower():
            reasons.append(("ok", f"Las dos fotos se hicieron con el mismo dispositivo ({dev_a})"))
        else:
            reasons.append(("medio", f"Dispositivos distintos: «{dev_b}» en el antes y «{dev_a}» en el después"))

    db, da = _date(b["_meta"]), _date(a["_meta"])
    if db and da:
        secs = (da - db).total_seconds()
        if secs < 0:
            reasons.append(("alto", "La foto del después tiene una fecha ANTERIOR a la del antes"))
        else:
            reasons.append(("ok", f"El después se hizo {_gap(secs)} más tarde que el antes ({db:%d/%m/%Y %H:%M} → {da:%d/%m/%Y %H:%M})"))
    if not (dev_a or da) and not (dev_b or db):
        reasons.append(("info", "Ninguna foto tiene datos de cámara ni fecha: no se pueden comprobar. "
                                "Pide las fotos por un formulario con subida de archivos, no por Teams o email."))

    levels = {lvl for lvl, _ in reasons}
    risk = "alto" if "alto" in levels else "medio" if "medio" in levels else "bajo"
    order = {"alto": 0, "medio": 1, "info": 2, "ok": 3}
    reasons.sort(key=lambda x: order[x[0]])
    return {"risk": risk, "reasons": [{"level": lvl, "text": t} for lvl, t in reasons]}


@app.post("/compare")
async def compare_endpoint(before: UploadFile = File(...), after: UploadFile = File(...), claim: str = Form("")):
    data_b, data_a = await _read(before), await _read(after)
    rb = await _analyze_bytes(data_b, before.filename, claim)
    ra = await _analyze_bytes(data_a, after.filename, claim)
    _save(rb, claim, "before")
    _save(ra, claim, "after")
    try:
        sim = await run_in_threadpool(compare, Image.open(io.BytesIO(data_b)), Image.open(io.BytesIO(data_a)))
    except Exception as e:
        sim = {"kind": "unknown", "text": f"No se pudieron comparar las imágenes ({type(e).__name__})", "map": None}
    return {"claim": claim, "before": _public(rb), "after": _public(ra), "similarity": sim,
            **warranty_risk(rb, ra, sim)}


@app.get("/history")
def history_list(limit: int = 100):
    """Últimas fotos registradas (sin miniaturas)."""
    with history._db() as c:
        rows = c.execute("SELECT reclamacion, rol, archivo, fecha FROM fotos ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{"claim": r[0], "role": r[1], "file": r[2], "date": r[3]} for r in rows]
