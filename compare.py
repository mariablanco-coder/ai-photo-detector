"""Comparación antes/después: ¿la foto del «después» se ha fabricado a partir de la del «antes»?

Dos pruebas:

1. Geometría (puntos clave SIFT). Se buscan puntos reconocibles (costuras, logo, etiquetas, bordes del
   fondo) en las dos fotos y se comprueba si TODOS encajan con una sola transformación (homografía).
   Para destruir un artículo de verdad hay que cogerlo y manipularlo, así que el artículo nunca vuelve
   a quedar exactamente igual respecto al fondo. Si el logo, la cintura y la etiqueta del fondo siguen
   en la misma posición relativa, el «después» es la misma escena retocada (ChatGPT, Gemini, inpainting…),
   aunque la IA haya cambiado el tamaño, estirado o redibujado todos los píxeles.

2. Detalle fino. Tras alinear las fotos, si gran parte del «después» es idéntica píxel a píxel al
   «antes», se editó directamente encima.
"""
import base64

import cv2
import numpy as np
from PIL import Image, ImageOps

from segment import item_mask

WORK = 1024          # lado mayor de trabajo
BLOCK = 32
SAME_NCC = 0.90
CHANGED_NCC = 0.50
CHANGED_DIFF = 25
MIN_TEXTURE = 2.0
RANSAC_PX = 4.0      # tolerancia de la homografía, en píxeles a tamaño de trabajo
# Umbrales de geometría — ajustar con casos reales
GEO_HIGH_INLIERS, GEO_HIGH_COVER = 25, 0.25
GEO_MID_INLIERS, GEO_MID_COVER = 12, 0.15
ITEM_STATIC = 8      # puntos del artículo que encajan con el fondo → el artículo no se ha movido
ITEM_RIGID = 20      # puntos del artículo con exactamente la misma forma (arrugas, costuras)


def _gray(img: Image.Image):
    img = ImageOps.exif_transpose(img).convert("RGB")
    s = WORK / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    rgb = np.asarray(img)
    return rgb, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def geometry(g1: np.ndarray, g2: np.ndarray) -> dict:
    """Empareja puntos SIFT y cuenta cuántos encajan con una única homografía."""
    sift = cv2.SIFT_create(5000)
    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)
    out = {"matches": 0, "inliers": 0, "cover": 0.0, "H": None, "pts_after": [], "src": None, "dst": None}
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return out
    pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    out["matches"] = len(good)
    if len(good) < 8:
        return out
    src = np.float32([k1[m.queryIdx].pt for m in good])   # antes
    dst = np.float32([k2[m.trainIdx].pt for m in good])   # después
    out.update(src=src, dst=dst)
    H, mask = cv2.findHomography(dst, src, cv2.RANSAC, RANSAC_PX)  # después → antes
    if H is None:
        return out
    inl = mask.ravel().astype(bool)
    # Cobertura: en qué parte de la foto están los puntos que encajan (rejilla 6×6)
    h, w = g1.shape
    cells = {(int(y * 6 / h), int(x * 6 / w)) for x, y in src[inl]}
    out.update(inliers=int(inl.sum()), cover=len(cells) / 36, H=H, pts_after=dst[inl].tolist())
    return out


def item_check(src, dst, mask) -> dict | None:
    """¿Se ha movido el artículo respecto al fondo?

    Ajusta la transformación SOLO con los puntos del fondo y mira cuántos puntos del artículo
    encajan con ella. Si encajan, el artículo sigue exactamente donde estaba → no se ha manipulado.
    """
    if mask is None or src is None or len(src) < 8:
        return None
    h, w = mask.shape
    k = max(3, round(max(h, w) * 0.02))
    m8 = mask.astype(np.uint8)
    inner = cv2.dilate(m8, np.ones((k, k), np.uint8)) > 0          # artículo + su borde
    outer = cv2.dilate(m8, np.ones((3 * k, 3 * k), np.uint8)) > 0  # zona dudosa alrededor
    xy = np.clip(np.round(src).astype(int), 0, [w - 1, h - 1])
    on_item = inner[xy[:, 1], xy[:, 0]]
    on_bg = ~outer[xy[:, 1], xy[:, 0]]
    res = {"item_matches": int(on_item.sum()), "bg_matches": int(on_bg.sum()), "item_fit": 0,
           "item_self": 0, "bg_fit": False, "item_pts_after": []}
    if on_bg.sum() >= 8:
        Hb, mb = cv2.findHomography(dst[on_bg], src[on_bg], cv2.RANSAC, RANSAC_PX)
        if Hb is not None and mb.sum() >= 6:
            res["bg_fit"] = True
            if on_item.any():
                proj = cv2.perspectiveTransform(dst[on_item][None], Hb)[0]
                err = np.linalg.norm(proj - src[on_item], axis=1)
                fit = err < RANSAC_PX
                res["item_fit"] = int(fit.sum())
                res["item_pts_after"] = dst[on_item][fit].tolist()
    if on_item.sum() >= 8:
        Hi, mi = cv2.findHomography(dst[on_item], src[on_item], cv2.RANSAC, RANSAC_PX)
        if Hi is not None:
            res["item_self"] = int(mi.sum())
            if not res["item_pts_after"]:
                res["item_pts_after"] = dst[on_item][mi.ravel().astype(bool)].tolist()
    return res


def _ncc(x, y):
    x = x - x.mean()
    y = y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d else 0.0


def compare(before: Image.Image, after: Image.Image) -> dict:
    rgb_a, ga = _gray(before)
    rgb_b, gb = _gray(after)
    geo = geometry(ga, gb)
    mask = item_mask(rgb_a)
    item = item_check(geo["src"], geo["dst"], mask)

    # Alinear el «después» sobre el «antes» (con la homografía si existe; si no, solo tamaño)
    h, w = ga.shape
    if geo["H"] is not None and geo["inliers"] >= GEO_MID_INLIERS:
        gbw = cv2.warpPerspective(gb, geo["H"], (w, h))
        valid = cv2.warpPerspective(np.full_like(gb, 255), geo["H"], (w, h)) > 0
    else:
        gbw = cv2.resize(gb, (w, h), interpolation=cv2.INTER_AREA)
        valid = np.ones_like(ga, bool)

    fa, fb = ga.astype(np.float32), gbw.astype(np.float32)
    ha = fa - cv2.GaussianBlur(fa, (0, 0), 2)
    hb = fb - cv2.GaussianBlur(fb, (0, 0), 2)
    rows, cols = h // BLOCK, w // BLOCK
    same = np.zeros((rows, cols), bool)
    changed = np.zeros((rows, cols), bool)
    n_tex = n_valid = 0
    for i in range(rows):
        for j in range(cols):
            s = np.s_[i * BLOCK:(i + 1) * BLOCK, j * BLOCK:(j + 1) * BLOCK]
            if not valid[s].all():
                continue
            n_valid += 1
            x, y = ha[s], hb[s]
            big_diff = np.abs(fa[s] - fb[s]).mean() > CHANGED_DIFF
            if x.std() > MIN_TEXTURE and y.std() > MIN_TEXTURE:
                n_tex += 1
                c = _ncc(x, y)
                same[i, j] = c >= SAME_NCC
                changed[i, j] = c < CHANGED_NCC or big_diff
            else:
                changed[i, j] = big_diff
    same_ratio = float(same.sum() / n_tex) if n_tex else 0.0
    changed_ratio = float(changed.sum() / n_valid) if n_valid else 0.0
    inl, cover = geo["inliers"], geo["cover"]

    if same_ratio >= 0.85 and changed_ratio < 0.02:
        kind, text = "same", "Es la misma foto: el «después» no muestra ningún cambio respecto al «antes»."
    elif same_ratio >= 0.40:
        kind = "derived"
        text = (f"El «después» es una edición del «antes»: el {round(same_ratio * 100)} % de la imagen es idéntico "
                f"píxel a píxel y solo cambia una zona. Una foto nueva de verdad nunca coincide así.")
    elif item and item["item_fit"] >= ITEM_STATIC:
        kind = "item_static"
        text = (f"El artículo no se ha movido: {item['item_fit']} puntos del propio artículo (logo, costuras, cintura, "
                f"bordes) siguen exactamente en la misma posición respecto al fondo. Para destruirlo hay que cogerlo y "
                f"moverlo, así que el «después» es casi seguro el «antes» retocado con IA.")
    elif item and item["item_self"] >= ITEM_RIGID:
        kind = "item_rigid"
        text = (f"El artículo conserva exactamente la misma forma: {item['item_self']} puntos de sus arrugas y costuras "
                f"encajan. Al manipular una prenda para destruirla, sus arrugas cambian. Revísalo a mano.")
    elif item and item["bg_fit"] and item["item_matches"] >= 4 and item["item_fit"] <= 2:
        kind = "item_moved"
        text = ("El fondo es el mismo pero el artículo se ha movido, como cabe esperar en una destrucción real.")
    elif inl >= GEO_HIGH_INLIERS and cover >= GEO_HIGH_COVER:
        kind = "regenerated"
        text = (f"Misma escena: {inl} puntos del artículo y del fondo (costuras, logo, etiquetas, bordes) siguen "
                f"exactamente en la misma posición relativa. Para destruir un artículo hay que cogerlo y moverlo, "
                f"así que esto apunta a una foto retocada con IA a partir del «antes».")
    elif inl >= GEO_MID_INLIERS and cover >= GEO_MID_COVER:
        kind = "similar"
        text = (f"{inl} puntos coinciden en la misma posición. Puede ser una edición con IA o una foto hecha "
                f"sin mover nada: revísalas a mano.")
    elif n_tex < 20 and geo["matches"] < 8:
        kind, text = "unknown", "Las fotos tienen muy poco detalle para compararlas con fiabilidad."
    else:
        kind, text = "different", f"Son fotos distintas (solo {inl} puntos coinciden), como cabe esperar si se hizo una foto nueva."

    # Mapa sobre el «después»
    over = rgb_b.astype(np.float32).copy()
    if kind in ("derived", "same", "similar") and geo["H"] is not None:
        Hinv = np.linalg.inv(geo["H"])
        tint = np.zeros((h, w, 3), np.float32)
        alpha = np.zeros((h, w), np.float32)
        for i in range(rows):
            for j in range(cols):
                s = np.s_[i * BLOCK:(i + 1) * BLOCK, j * BLOCK:(j + 1) * BLOCK]
                if changed[i, j]:
                    tint[s], alpha[s] = (255, 180, 80), 0.55
                elif same[i, j]:
                    tint[s], alpha[s] = (40, 200, 90), 0.4
        H2, W2 = over.shape[:2]
        tint = cv2.warpPerspective(tint, Hinv, (W2, H2))
        alpha = cv2.warpPerspective(alpha, Hinv, (W2, H2))[..., None]
        over = over * (1 - alpha) + tint * alpha
    over = np.clip(over, 0, 255).astype(np.uint8)
    r = max(4, round(max(over.shape[:2]) / 160))
    item_kinds = ("item_static", "item_rigid", "item_moved")
    # El contorno solo se dibuja cuando la conclusión se basa en él (si no, podría ser una separación fallida)
    if mask is not None and geo["H"] is not None and kind in item_kinds:
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        Hinv = np.linalg.inv(geo["H"])
        for c in cnts:
            pc = cv2.perspectiveTransform(c.astype(np.float32), Hinv).astype(np.int32)
            cv2.polylines(over, [pc], True, (60, 200, 255), max(2, r // 2), cv2.LINE_AA)
    if kind in ("regenerated", "similar", "derived", "same", "item_static", "item_rigid"):
        item_pts = (item or {}).get("item_pts_after") or [] if kind in item_kinds else []
        if item_pts:  # puntos del fondo pequeños en blanco; los del artículo, en verde
            for x, y in geo["pts_after"]:
                cv2.circle(over, (round(x), round(y)), max(2, r // 2), (255, 255, 255), -1, cv2.LINE_AA)
        else:         # no se pudo separar el artículo: todos los puntos coincidentes en verde
            item_pts = geo["pts_after"]
        for x, y in item_pts:
            cv2.circle(over, (round(x), round(y)), r + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(over, (round(x), round(y)), r, (20, 200, 80), -1, cv2.LINE_AA)
    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(over, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])

    return {
        "kind": kind,
        "text": text,
        "same_ratio": round(same_ratio, 3),
        "changed_ratio": round(changed_ratio, 3),
        "matches": geo["matches"],
        "inliers": inl,
        "cover": round(cover, 3),
        "item": {k: v for k, v in (item or {}).items() if k != "item_pts_after"},
        "map": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode() if ok else None,
    }
