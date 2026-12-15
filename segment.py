"""Separa el artículo del fondo.

Usa rembg (modelo U²-Net, gratuito) si está instalado: `pip install rembg onnxruntime`.
Si no, usa GrabCut de OpenCV, que no necesita descargar nada y funciona bien cuando el artículo
está en el centro sobre un fondo distinto.
"""
import threading

import cv2
import numpy as np

_session = None
_lock = threading.Lock()
method = "grabcut"


def _rembg_mask(rgb: np.ndarray):
    global _session, method
    from PIL import Image
    from rembg import new_session, remove
    with _lock:
        if _session is None:
            _session = new_session("u2net")
    m = remove(Image.fromarray(rgb), session=_session, only_mask=True)
    method = "rembg"
    return np.asarray(m) > 127


def _grabcut_mask(rgb: np.ndarray):
    h, w = rgb.shape[:2]
    s = 512 / max(h, w)
    small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    sh, sw = small.shape[:2]
    mx, my = round(sw * 0.05), round(sh * 0.05)
    mask = np.zeros((sh, sw), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), mask, (mx, my, sw - 2 * mx, sh - 2 * my), bgd, fgd, 5,
                cv2.GC_INIT_WITH_RECT)
    fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    return cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST) > 0


def item_mask(rgb: np.ndarray):
    """Máscara booleana del artículo, o None si no se puede separar con fiabilidad."""
    try:
        m = _rembg_mask(rgb)
    except Exception:
        try:
            m = _grabcut_mask(rgb)
        except Exception:
            return None
    # Quedarse con la mancha más grande y rellenar huecos
    m = m.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == big).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(m, cnts, -1, 1, -1)
    frac = m.mean()
    if frac < 0.05 or frac > 0.95:
        return None
    return m.astype(bool)
