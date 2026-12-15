"""Análisis por lotes de reclamaciones de garantía.

Estructura esperada (una subcarpeta por reclamación; el nombre de la carpeta es el nº de reclamación):

    Reclamaciones/
        R-1001/  antes.jpg   despues.jpg
        R-1002/  IMG_0001.jpg  IMG_0002.png
        ...

Cómo distingue el antes y el después:
  1. Por el nombre del archivo: «antes»/«before» y «despues»/«después»/«after».
  2. Si no, con dos fotos: por la fecha de la cámara (EXIF); si no hay, por orden de nombre.
     En el Excel se indica cuándo el orden se ha deducido, para revisarlo.

Uso (desde la carpeta detector-ia):
    .\\.venv\\Scripts\\python.exe batch.py "C:\\ruta\\Reclamaciones"

Los resultados se guardan en Reclamaciones\\_Resultados\\ (resultados.xlsx + mapas\\). El estado interno y el
registro se guardan en el PC, en detector-ia\\estado\\, para que no se vean en la carpeta compartida.
Solo se analizan las reclamaciones nuevas o cuyas fotos han cambiado desde la última vez, así que se
puede ejecutar cada hora con una tarea programada.

Opciones:
    --todo             volver a analizar todas las reclamaciones
    --sin-historial    no guardar las fotos en historial.db
    --con-pixeles      añadir el análisis de píxeles (más lento y poco fiable; solo informativo)
"""
import argparse
import base64
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

import history
from app import _date, warranty_risk
from compare import compare
from metadata import evaluate, extract

EXT = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}
BEFORE_WORDS = ("antes", "before", "previo", "dano", "daño")
AFTER_WORDS = ("despues", "después", "after", "destruid", "destrucc")
RISK_ORDER = {"alto": 0, "medio": 1, "bajo": 2, "error": 3}
FILL = {"alto": "FFD9A8", "medio": "FFF1B3", "bajo": "C9ECD8", "error": "E4E1EF"}


def pick_pair(folder: Path):
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT)
    if len(files) < 2:
        raise ValueError(f"Hacen falta 2 fotos y hay {len(files)}")
    low = {p: p.stem.lower() for p in files}
    before = [p for p in files if any(w in low[p] for w in BEFORE_WORDS)]
    after = [p for p in files if any(w in low[p] for w in AFTER_WORDS)]
    if len(before) == 1 and len(after) == 1 and before[0] != after[0]:
        return before[0], after[0], "por nombre"
    if len(files) > 2:
        raise ValueError("Hay más de 2 fotos: nombra una «antes» y otra «despues»")
    a, b = files
    da, db = _date(extract(a.read_bytes())), _date(extract(b.read_bytes()))
    if da and db and da != db:
        return (a, b, "deducido por fecha EXIF") if da < db else (b, a, "deducido por fecha EXIF")
    return a, b, "deducido por nombre (REVISAR)"


def analyze_file(path: Path, claim: str, with_pixels: bool):
    data = path.read_bytes()
    meta = extract(data)
    img = Image.open(io.BytesIO(data))
    img.load()
    fp = history.fingerprint(data, img)
    pixels = {}
    if with_pixels:
        from pixels import ai_probability
        pixels = {k: v for k, v in ai_probability(img).items() if k != "raw"}
    return {"_meta": meta, "_fp": fp, "name": path.name, "duplicates": history.find_duplicates(fp, claim),
            "evidence": evaluate(meta), "pixels": pixels, "img": img}


def process(folder: Path, out: Path, save_history: bool, with_pixels: bool) -> dict:
    claim = folder.name
    fb, fa, order = pick_pair(folder)
    rb = analyze_file(fb, claim, with_pixels)
    ra = analyze_file(fa, claim, with_pixels)
    sim = compare(rb["img"], ra["img"])
    risk = warranty_risk(rb, ra, sim)
    if save_history:
        history.save(rb["_fp"], claim, "before", fb.name)
        history.save(ra["_fp"], claim, "after", fa.name)
    map_path = None
    if sim.get("map"):
        map_path = out / "mapas" / f"{claim}.jpg"
        map_path.write_bytes(base64.b64decode(sim["map"].split(",", 1)[1]))
    item = sim.get("item") or {}
    return {
        "claim": claim, "risk": risk["risk"],
        "main": risk["reasons"][0]["text"] if risk["reasons"] else "",
        "all": "\n".join(f"[{r['level'].upper()}] {r['text']}" for r in risk["reasons"]),
        "item_pts": item.get("item_fit", ""), "scene_pts": sim.get("inliers", ""),
        "before": fb.name, "after": fa.name, "order": order,
        "map": f"mapas/{claim}.jpg" if map_path else "", "date": datetime.now().strftime("%d/%m/%Y %H:%M"),
    }


def write_excel(rows: list[dict], path: Path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    ws = wb.active
    ws.title = "Resultados"
    head = ["Reclamación", "Riesgo", "Motivo principal", "Todos los motivos", "Puntos del artículo",
            "Puntos de la escena", "Foto antes", "Foto después", "Orden antes/después", "Mapa", "Analizada"]
    ws.append(head)
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = PatternFill("solid", fgColor="E3D9F7")
    for r in rows:
        ws.append([r["claim"], r["risk"].capitalize(), r["main"], r["all"], r["item_pts"], r["scene_pts"],
                   r["before"], r["after"], r["order"], "Abrir mapa" if r["map"] else "", r.get("date", "")])
        row = ws.max_row
        ws.cell(row, 2).fill = PatternFill("solid", fgColor=FILL.get(r["risk"], "FFFFFF"))
        ws.cell(row, 2).font = Font(bold=True)
        if r["map"]:
            link = ws.cell(row, 10)
            link.hyperlink = r["map"]  # ruta relativa: funciona en cualquier PC con la carpeta sincronizada
            link.font = Font(color="1F3A5C", underline="single")
        if "REVISAR" in r["order"]:
            ws.cell(row, 9).fill = PatternFill("solid", fgColor="FFF1B3")
        for col in (3, 4):
            ws.cell(row, col).alignment = Alignment(wrap_text=True, vertical="top")
    for col, w in zip("ABCDEFGHIJK", (14, 10, 60, 80, 10, 10, 22, 22, 24, 12, 16)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions

    s = wb.create_sheet("Resumen")
    s.append(["Riesgo", "Reclamaciones"])
    for lvl in ("alto", "medio", "bajo", "error"):
        s.append([lvl.capitalize(), sum(r["risk"] == lvl for r in rows)])
        s.cell(s.max_row, 1).fill = PatternFill("solid", fgColor=FILL[lvl])
    s.append(["Total", len(rows)])
    s.column_dimensions["A"].width = 14
    s.column_dimensions["B"].width = 16
    s.append([])
    s.append(["Actualizado", datetime.now().strftime("%d/%m/%Y %H:%M")])
    s.append(["", "(el Excel solo cambia cuando hay reclamaciones nuevas o modificadas)"])
    try:
        wb.save(path)
        return path
    except PermissionError:  # alguien tiene el Excel abierto
        alt = path.with_name(f"resultados (actualizado {datetime.now():%Y-%m-%d %H-%M}).xlsx")
        wb.save(alt)
        return alt


def signature(folder: Path) -> str:
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXT)
    return "|".join(f"{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}" for p in files)


def main():
    ap = argparse.ArgumentParser(description="Analiza en lote carpetas de reclamaciones (antes/después).")
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("--todo", action="store_true")
    ap.add_argument("--sin-historial", action="store_true")
    ap.add_argument("--con-pixeles", action="store_true")
    a = ap.parse_args()

    root = a.carpeta.resolve()
    if not root.is_dir():
        sys.exit(f"No existe la carpeta: {root}")
    out = root / "_Resultados"
    (out / "mapas").mkdir(parents=True, exist_ok=True)
    # estado y registro se guardan en el PC (no en la carpeta compartida), uno por carpeta analizada
    local = Path(__file__).resolve().parent / "estado"
    local.mkdir(exist_ok=True)
    tag = "".join(c if c.isalnum() or c in "-_" else "_" for c in root.name)
    state_file = local / f"estado_{tag}.json"
    log_file = local / f"registro_{tag}.log"
    for old, new in ((out / "estado.json", state_file), (out / "registro.log", log_file)):
        try:
            if old.exists():  # migrar desde versiones anteriores
                if not new.exists():
                    new.write_bytes(old.read_bytes())
                old.unlink()
        except OSError:
            pass  # sin permisos sobre el archivo antiguo: se ignora
    try:
        state = {} if a.todo else json.loads(state_file.read_text("utf-8"))
    except (FileNotFoundError, ValueError):
        state = {}

    folders = sorted(p for p in root.iterdir()
                     if p.is_dir() and not p.name.startswith(("_", ".", "resultados_")))
    new_state, done, t0 = {}, 0, time.time()
    for i, f in enumerate(folders, 1):
        sig = signature(f)
        if f.name in state and state[f.name]["sig"] == sig:
            new_state[f.name] = state[f.name]
            continue
        print(f"[{i}/{len(folders)}] {f.name} … ", end="", flush=True)
        try:
            r = process(f, out, not a.sin_historial, a.con_pixeles)
            print(r["risk"].upper())
        except Exception as e:
            r = {"claim": f.name, "risk": "error", "main": f"Error: {e}", "all": f"{type(e).__name__}: {e}",
                 "item_pts": "", "scene_pts": "", "before": "", "after": "", "order": "", "map": "",
                 "date": datetime.now().strftime("%d/%m/%Y %H:%M")}
            print(f"ERROR ({e})")
            sig = ""  # reintentar la próxima vez (p. ej. si aún faltaba subir una foto)
        new_state[f.name] = {"sig": sig, "row": r}
        done += 1

    rows = sorted((v["row"] for v in new_state.values()), key=lambda r: (RISK_ORDER[r["risk"]], r["claim"]))
    state_file.write_text(json.dumps(new_state, ensure_ascii=False, indent=1), "utf-8")
    xlsx = out / "resultados.xlsx"
    changed = {k: v["row"] for k, v in new_state.items()} != {k: v["row"] for k, v in state.items()}
    if changed or not xlsx.exists():
        # Solo se reescribe el Excel si hay cambios: así no hay conflictos con quien lo tenga abierto
        xlsx = write_excel(rows, xlsx)
    else:
        xlsx = Path("sin cambios, Excel no modificado")
    n = {lvl: sum(r["risk"] == lvl for r in rows) for lvl in RISK_ORDER}
    msg = (f"{datetime.now():%d/%m/%Y %H:%M} · analizadas ahora: {done} · total: {len(rows)} · "
           f"alto: {n['alto']} · medio: {n['medio']} · bajo: {n['bajo']} · error: {n['error']} · "
           f"{time.time() - t0:.0f} s · {xlsx.name}")
    print("\n" + msg)
    with open(log_file, "a", encoding="utf-8") as log:
        log.write(msg + "\n")


if __name__ == "__main__":
    main()
