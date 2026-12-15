"""Lectura de metadatos y búsqueda de huellas de IA (C2PA, IPTC, EXIF, parámetros de generadores)."""
import io
import re

from PIL import ExifTags, Image

AI_NAMES = [
    ("Midjourney", re.compile(r"midjourney", re.I)),
    ("DALL·E", re.compile(r"DALL[·\-\s]?E")),
    ("OpenAI / ChatGPT", re.compile(r"OpenAI|ChatGPT|GPT-4o|gpt-image", re.I)),
    ("Adobe Firefly", re.compile(r"Firefly")),
    ("Stable Diffusion", re.compile(r"Stable ?Diffusion|SDXL|sd_xl|DreamStudio|stability\.ai", re.I)),
    ("Google Imagen / Gemini", re.compile(r"Google Imagen|Imagen [234]|imagen-[234]|Gemini|Made with Google AI|SynthID")),
    ("Microsoft Designer / Bing", re.compile(r"Bing Image Creator|Microsoft Designer|Image Creator from Designer")),
    ("Leonardo.Ai", re.compile(r"Leonardo\.?Ai", re.I)),
    ("Ideogram", re.compile(r"Ideogram", re.I)),
    ("FLUX", re.compile(r"FLUX\.1|black-forest-labs", re.I)),
    ("NovelAI", re.compile(r"NovelAI", re.I)),
    ("ComfyUI", re.compile(r"ComfyUI", re.I)),
    ("Automatic1111 / Forge", re.compile(r"AUTOMATIC1111|stable-diffusion-webui|sd-webui", re.I)),
    ("InvokeAI", re.compile(r"InvokeAI|invokeai_metadata|sd-metadata", re.I)),
    ("Grok / xAI", re.compile(r"\bGrok\b|xAI Aurora")),
    ("Runway", re.compile(r"RunwayML|Runway Gen", re.I)),
    ("Krea", re.compile(r"Krea\.ai", re.I)),
    ("Playground AI", re.compile(r"Playground ?AI|playgroundai", re.I)),
    ("NightCafe", re.compile(r"NightCafe", re.I)),
    ("Craiyon", re.compile(r"Craiyon", re.I)),
    ("Kandinsky", re.compile(r"Kandinsky", re.I)),
    ("Recraft", re.compile(r"Recraft", re.I)),
    ("Seedream / ByteDance", re.compile(r"Seedream|Doubao", re.I)),
    ("Meta AI", re.compile(r"Imagine with Meta|Meta AI")),
    ("Canva AI", re.compile(r"Canva Magic Media|Dream Lab")),
]

AI_SIZES = {
    (512, 512), (768, 768), (1024, 1024), (1024, 1792), (1792, 1024), (1536, 1024), (1024, 1536),
    (832, 1216), (1216, 832), (896, 1152), (1152, 896), (768, 1344), (1344, 768), (640, 1536),
    (1536, 640), (2048, 2048), (1456, 816), (816, 1456), (1232, 928), (928, 1232),
}

EXIF_LABELS = {
    "Make": "Marca", "Model": "Modelo", "Software": "Software", "ImageDescription": "Descripción",
    "Artist": "Autor", "Copyright": "Copyright", "DateTime": "Fecha", "DateTimeOriginal": "Fecha original",
    "ExposureTime": "Exposición", "FNumber": "Apertura", "ISOSpeedRatings": "ISO", "PhotographicSensitivity": "ISO",
    "FocalLength": "Focal", "LensMake": "Marca objetivo", "LensModel": "Objetivo", "UserComment": "Comentario",
}

SKIP_INFO = {"exif", "icc_profile", "dpi", "jfif", "jfif_version", "jfif_unit", "jfif_density", "progressive",
             "progression", "adobe", "adobe_transform", "photoshop", "transparency", "gamma", "interlace",
             "aspect", "srgb", "chromaticity", "duration", "loop", "background", "mp", "mpoffset"}


def _txt(v) -> str:
    if isinstance(v, bytes):
        if v[:8] in (b"ASCII\0\0\0", b"UNICODE\0", b"JIS\0\0\0\0\0", b"\0" * 8):
            enc = "utf-16" if v[:7] == b"UNICODE" else "utf-8"
            v = v[8:].decode(enc, "replace")
        else:
            v = v.decode("utf-8", "replace")
    return str(v).replace("\x00", "").strip()


def _num(v):
    if isinstance(v, tuple) and len(v) == 2 and v[1]:
        return v[0] / v[1]
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def extract(data: bytes) -> dict:
    meta = {"format": None, "width": None, "height": None, "exif": {}, "texts": {}, "xmp": "", "c2pa": "", "comments": []}
    try:
        img = Image.open(io.BytesIO(data))
        meta["format"] = img.format
        meta["width"], meta["height"] = img.size

        exif = img.getexif()
        tags = dict(exif.items())
        try:
            tags.update(exif.get_ifd(ExifTags.IFD.Exif))
            if exif.get_ifd(ExifTags.IFD.GPSInfo):
                meta["exif"]["GPS"] = "sí"
        except Exception:
            pass
        for tag, val in tags.items():
            label = EXIF_LABELS.get(ExifTags.TAGS.get(tag, ""))
            if not label:
                continue
            n = _num(val) if label in ("Exposición", "Apertura", "ISO", "Focal") else None
            out = n if n is not None else _txt(val)
            if out not in ("", None):
                meta["exif"][label] = out

        for k, v in img.info.items():
            if k in ("xmp", "XML:com.adobe.xmp"):
                meta["xmp"] += _txt(v)
            elif k == "comment":
                meta["comments"].append(_txt(v))
            elif k not in SKIP_INFO and isinstance(v, (str, bytes)):
                meta["texts"][k] = _txt(v)
    except Exception:
        pass

    raw = data.decode("latin-1")
    if not meta["xmp"]:
        i = raw.find("<x:xmpmeta")
        j = raw.find("</x:xmpmeta>", i)
        if i >= 0 and j > i:
            meta["xmp"] = data[i:j + 12].decode("utf-8", "replace")
    m = re.search(r"jumb|c2pa\.|caBX", raw)
    if m:
        meta["c2pa"] = raw[max(0, m.start() - 2000): m.start() + 300_000]
    return meta


def _fmt(label, v):
    if not isinstance(v, float):
        return str(v)
    if label == "Exposición":
        return f"{v:g} s" if v >= 1 else f"1/{round(1 / v)} s" if v else "0 s"
    if label == "Apertura":
        return f"f/{v:.1f}"
    if label == "Focal":
        return f"{round(v)} mm"
    if label == "ISO":
        return f"ISO {round(v)}"
    return f"{v:g}"


def evaluate(meta: dict) -> list[dict]:
    ev: list[dict] = []

    def add(k, t):
        if not any(e["t"] == t for e in ev):
            ev.append({"k": k, "t": t})

    text_blob = "\n".join(f"{k}: {v}" for k, v in meta["texts"].items())
    exif_blob = "\n".join(f"{k}: {v}" for k, v in meta["exif"].items())
    all_text = "\n".join([text_blob, exif_blob, meta["xmp"], meta["c2pa"], *meta["comments"]])

    if meta["c2pa"]:
        g = re.search(r"claim_generator[\s\S]{1,3}?([\x20-\x7e]{3,80})", meta["c2pa"])
        add("info", "Tiene Content Credentials (C2PA)" + (f", creadas por «{g.group(1).strip()}»" if g else ""))

    for s in set(re.findall(r"digitalsourcetype/([A-Za-z]+)", all_text, re.I)):
        if s == "trainedAlgorithmicMedia":
            add("ia", "Declara su origen como «generado por IA» (IPTC trainedAlgorithmicMedia)")
        elif s == "compositeWithTrainedAlgorithmicMedia":
            add("edit", "Declara que contiene partes generadas con IA (p. ej. relleno generativo)")
        elif s == "algorithmicMedia":
            add("weak", "Declara que es una imagen creada por algoritmo (no necesariamente IA)")
        elif s == "digitalCapture":
            add("cam", "Declara su origen como captura de cámara")

    for k, v in meta["texts"].items():
        if k == "parameters" and re.search(r"Steps:\s*\d+", v) and "Sampler:" in v:
            first = v.split("\n")[0]
            add("ia", f"Parámetros de Stable Diffusion (Automatic1111/Forge). Prompt: «{first[:140]}{'…' if len(first) > 140 else ''}»")
        if k in ("prompt", "workflow") and re.search(r'"class_type"|"nodes"', v):
            add("ia", "Flujo de trabajo de ComfyUI incrustado en la imagen")
        if k in ("invokeai_metadata", "sd-metadata", "Dream"):
            add("ia", "Metadatos de InvokeAI")
    if re.search(r'"(sampler|steps|cfg_scale|noise_schedule|seed)"\s*:', text_blob + "".join(meta["comments"])):
        add("ia2", "Contiene parámetros típicos de generación (seed, steps, sampler)")
    if re.search(r"Job ID:\s*[0-9a-f-]{36}", all_text, re.I):
        add("ia", "Identificador de trabajo de Midjourney (Job ID)")

    soft = str(meta["exif"].get("Software", "")) + "\n" + meta["c2pa"]
    for name, rx in AI_NAMES:
        if rx.search(soft):
            add("ia", f"Creada con {name} (según el campo Software o las Content Credentials)")
        elif rx.search(all_text):
            add("ia2", f"Los metadatos mencionan {name}")

    ex = meta["exif"]
    if ex.get("Marca") or ex.get("Modelo"):
        add("cam", "Cámara: " + " ".join(str(x) for x in (ex.get("Marca"), ex.get("Modelo")) if x))
    shot = [_fmt(k, ex[k]) for k in ("Exposición", "Apertura", "ISO", "Focal") if k in ex]
    if len(shot) >= 2:
        add("cam", "Datos de disparo: " + " · ".join(shot))
    if ex.get("Objetivo"):
        add("cam", f"Objetivo: {ex['Objetivo']}")
    if ex.get("GPS"):
        add("info", "Incluye ubicación GPS")
    if ex.get("Software") and not any(e["k"] == "ia" and "Software" in e["t"] for e in ev):
        add("info", f"Software: {ex['Software']}")

    wh = (meta["width"], meta["height"])
    if wh in AI_SIZES and not any(e["k"] == "cam" for e in ev):
        add("weak", f"Mide {wh[0]}×{wh[1]}, un tamaño típico de generadores de IA")
    if not (meta["xmp"] or meta["c2pa"] or meta["exif"] or meta["texts"] or meta["comments"]):
        add("info", "No tiene metadatos: suelen borrarse al pasar por WhatsApp, Teams, redes sociales o capturas de pantalla")

    order = {"ia": 0, "edit": 1, "ia2": 2, "cam": 3, "weak": 4, "info": 5}
    ev.sort(key=lambda e: order[e["k"]])
    return ev


def metadata_rows(meta: dict) -> list[list]:
    rows = [[k, _fmt(k, v), False] for k, v in meta["exif"].items()]
    rows += [[f"Texto · {k}", v[:600] + ("…" if len(v) > 600 else ""), True] for k, v in meta["texts"].items()]
    rows += [["Comentario", c[:600], True] for c in meta["comments"]]
    if meta["xmp"]:
        rows.append(["XMP", meta["xmp"][:1500] + ("…" if len(meta["xmp"]) > 1500 else ""), True])
    if meta["c2pa"]:
        rows.append(["C2PA", "Presente", False])
    return rows
