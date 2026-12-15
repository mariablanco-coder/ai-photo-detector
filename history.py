"""Historial de fotos analizadas y detección de fotos repetidas entre reclamaciones.

Cada foto se guarda en historial.db (SQLite, junto a la app) con:
- su huella perceptual (pHash): dos fotos casi iguales tienen huellas casi iguales, aunque se hayan
  recomprimido, redimensionado o cambiado ligeramente de color;
- la huella de la foto en espejo (por si alguien la voltea);
- el número de reclamación, el papel (antes/después/suelta), el nombre de archivo y una miniatura.
"""
import base64
import hashlib
import io
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

DB = Path(__file__).parent / "historial.db"
MAX_DIST = 8          # bits distintos (de 64) para considerar dos fotos «la misma»
_lock = threading.Lock()


def _db():
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS fotos(
        id INTEGER PRIMARY KEY, sha TEXT, phash TEXT, phash_mirror TEXT, reclamacion TEXT,
        rol TEXT, archivo TEXT, fecha TEXT, miniatura BLOB)""")
    return c


def _phash(img: Image.Image) -> int:
    g = np.asarray(img.convert("L").resize((32, 32), Image.LANCZOS), np.float32)
    low = cv2.dct(g)[:8, :8].flatten()
    bits = low > np.median(low[1:])
    return sum(1 << i for i, b in enumerate(bits) if b)


def fingerprint(data: bytes, img: Image.Image) -> dict:
    img = ImageOps.exif_transpose(img).convert("RGB")
    th = img.copy()
    th.thumbnail((200, 200))
    buf = io.BytesIO()
    th.save(buf, "JPEG", quality=75)
    return {
        "sha": hashlib.sha256(data).hexdigest(),
        "phash": _phash(img),
        "phash_mirror": _phash(ImageOps.mirror(img)),
        "thumb": buf.getvalue(),
    }


def _dist(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def find_duplicates(fp: dict, claim: str = "") -> list[dict]:
    """Fotos ya vistas en OTRAS reclamaciones (o sin número) que son iguales o casi iguales."""
    claim = (claim or "").strip()
    out = []
    with _lock, _db() as c:
        rows = c.execute("SELECT sha, phash, phash_mirror, reclamacion, rol, archivo, fecha, miniatura FROM fotos").fetchall()
    for sha, ph, phm, rec, rol, arch, fecha, mini in rows:
        if claim and rec == claim:
            continue  # la misma reclamación analizada otra vez
        if sha == fp["sha"] and not claim and not rec:
            continue  # el mismo archivo probado otra vez sin número de reclamación
        d = min(_dist(fp["phash"], int(ph, 16)), _dist(fp["phash"], int(phm, 16)))
        exact = sha == fp["sha"]
        if exact or d <= MAX_DIST:
            out.append({
                "exact": exact, "dist": d, "claim": rec or "", "role": rol, "file": arch, "date": fecha,
                "mirror": not exact and _dist(fp["phash"], int(phm, 16)) < _dist(fp["phash"], int(ph, 16)),
                "thumb": "data:image/jpeg;base64," + base64.b64encode(mini).decode() if mini else None,
            })
    out.sort(key=lambda x: (not x["exact"], x["dist"]))
    return out[:5]


def save(fp: dict, claim: str, role: str, filename: str):
    claim = (claim or "").strip()
    with _lock, _db() as c:
        if c.execute("SELECT 1 FROM fotos WHERE sha=? AND reclamacion=?", (fp["sha"], claim)).fetchone():
            return
        c.execute("INSERT INTO fotos(sha, phash, phash_mirror, reclamacion, rol, archivo, fecha, miniatura) "
                  "VALUES (?,?,?,?,?,?,?,?)",
                  (fp["sha"], f"{fp['phash']:016x}", f"{fp['phash_mirror']:016x}", claim, role, filename,
                   datetime.now().strftime("%d/%m/%Y %H:%M"), fp["thumb"]))


def describe(d: dict) -> str:
    where = f"la reclamación {d['claim']}" if d["claim"] else "un análisis anterior sin número de reclamación"
    role = {"before": "foto del antes", "after": "foto del después", "single": "foto suelta"}.get(d["role"], "foto")
    how = "Es exactamente el mismo archivo" if d["exact"] else (
        "Es la misma foto volteada en espejo" if d["mirror"] else "Es prácticamente la misma foto")
    return f"{how} que la {role} «{d['file']}» de {where} ({d['date']})."
