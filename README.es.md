# Detector de fotos con IA (local y gratis)

Analiza cada imagen en dos capas:

1. **Metadatos**: Content Credentials (C2PA), IPTC `digitalSourceType`, EXIF de cámara y parámetros de generadores (Stable Diffusion, ComfyUI, InvokeAI, Midjourney…). Si encuentra una declaración de IA, el veredicto es seguro.
2. **Píxeles**: un modelo abierto de Hugging Face (por defecto `Atugil-Intelligence/Synas-Detect-1`, licencia MIT) que da una probabilidad de IA. Funciona aunque la foto no tenga metadatos (Teams, email, WhatsApp, capturas).

Todo se ejecuta en tu ordenador: las fotos no se envían a ningún servicio externo.

## Instalación (Windows, PowerShell)

```powershell
cd detector-ia
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu   # PyTorch solo CPU, más ligero
pip install -r requirements.txt
```

## Arranque

```powershell
uvicorn app:app --reload --port 8010
```

Abre http://127.0.0.1:8010 y arrastra las fotos.

La **primera vez** descarga el modelo (~1,2 GB) desde Hugging Face; la página muestra «Cargando el modelo…» hasta que esté listo. Después queda en caché (`%USERPROFILE%\.cache\huggingface`) y cada foto tarda unos segundos en CPU.

## Modo «Garantía: antes / después»

Pestaña pensada para reclamaciones de garantía con destrucción del artículo. Subes la foto del daño (antes) y la del artículo destruido (después) y devuelve un **riesgo alto / medio / bajo** con los motivos:

- **¿El después es una edición del antes?** Una foto nueva de verdad nunca coincide píxel a píxel con la anterior (la cámara se mueve, cambia el ruido del sensor). Si gran parte del «después» es idéntica al «antes» y solo cambia una zona, se fabricó a partir de él (inpainting / IA). El mapa marca en verde lo idéntico y en rojo lo que cambió.
- **¿Es la misma escena retocada?** Busca puntos reconocibles (costuras, logo, etiquetas, bordes del fondo) con SIFT y comprueba si todos encajan con una sola transformación. Para destruir un artículo hay que cogerlo y moverlo, así que su posición respecto al fondo siempre cambia. Si no cambia, el «después» es el «antes» retocado, aunque ChatGPT o Gemini hayan cambiado el tamaño o redibujado los píxeles. El mapa marca en verde esos puntos.
- **¿Es la misma foto?** Entonces no demuestra ninguna destrucción.
- **¿Se ha movido el artículo?** Separa el artículo del fondo (rembg si está instalado; si no, GrabCut de OpenCV) y comprueba si los puntos del propio artículo (logo, costuras, cintura) siguen en la misma posición respecto al fondo. Es la prueba más fuerte: el mapa dibuja en azul el contorno del artículo del «antes» sobre el «después» y en verde los puntos del artículo que no se han movido.
- **Fotos repetidas**: cada foto queda registrada en `historial.db` con su huella perceptual. Si una foto (aunque esté recomprimida, redimensionada o en espejo) ya apareció en otra reclamación, avisa con riesgo alto. Escribe el nº de reclamación para que no se avise de la misma reclamación analizada dos veces. `GET /history` lista las últimas fotos.
- **Fechas**: el después debe ser posterior al antes.
- **Dispositivo**: lo normal es el mismo móvil en las dos.
- **Análisis de píxeles y metadatos de IA** de cada foto.

Los umbrales están al principio de `compare.py` (`SAME_NCC`, `GEO_HIGH_INLIERS`, `GEO_HIGH_COVER`…). Ajústalos con casos reales.

Nota: si el cliente fotografía con un trípode o soporte fijo, el fondo puede coincidir mucho; revisa el mapa antes de rechazar.

### Mejor separación del artículo (opcional)

```powershell
.\.venv\Scripts\python.exe -m pip install rembg onnxruntime
```

La primera vez descarga el modelo U²-Net (~170 MB). Sin rembg se usa GrabCut, que funciona bien con el artículo en el centro sobre un fondo distinto.

## Análisis por lotes (muchas reclamaciones)

Pon cada reclamación en su propia subcarpeta (el nombre de la carpeta es el nº de reclamación), con las dos fotos dentro:

```
Reclamaciones/
  R-1001/  antes.jpg  despues.jpg
  R-1002/  IMG_0001.jpg  IMG_0002.png
```

El script distingue el antes y el después por el nombre del archivo («antes», «despues»/«después», «before», «after»). Si no, usa la fecha de la cámara, y si tampoco hay, el orden alfabético (en el Excel aparece «REVISAR»).

```powershell
.\.venv\Scripts\python.exe batch.py "C:\ruta\Reclamaciones"
```

Los resultados se guardan en `Reclamaciones\_Resultados\`:
- `resultados.xlsx`: una fila por reclamación, ordenada de más a menos riesgo, con los motivos y un enlace al mapa; y una hoja «Resumen» con el recuento y la hora de la última actualización.
- `mapas\`: la imagen del mapa de cada reclamación.
- El registro (una línea por ejecución) y el estado interno se guardan en el PC, en `detector-ia\estado\`, no en la carpeta compartida.

Solo analiza las reclamaciones **nuevas o cuyas fotos han cambiado**; las que dieron error (p. ej. falta una foto) se reintentan cada vez. `--todo` vuelve a analizarlas todas. Si alguien tiene el Excel abierto, guarda una copia «resultados (actualizado …).xlsx».

### Tarea programada (cada hora)

1. Elige la carpeta donde se dejan las reclamaciones (puede ser una carpeta de SharePoint/OneDrive sincronizada en el PC) y copia su ruta.
2. En PowerShell (cambia la ruta de `$carpeta`):

```powershell
$carpeta = "C:\ruta\a\Reclamaciones"
$app = "$HOME\Documents\detector-ia"
$accion = New-ScheduledTaskAction -Execute "$app\.venv\Scripts\pythonw.exe" -Argument "batch.py `"$carpeta`"" -WorkingDirectory $app
$disparador = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddHours(8) -RepetitionInterval (New-TimeSpan -Hours 1)
$ajustes = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2)
Register-ScheduledTask -TaskName "Detector IA garantias" -Action $accion -Trigger $disparador -Settings $ajustes -Description "Analiza cada hora las reclamaciones nuevas"
```

Probarla ahora: `Start-ScheduledTask -TaskName "Detector IA garantias"` y mirar `detector-ia\estado\registro_*.log`.
Quitarla: `Unregister-ScheduledTask -TaskName "Detector IA garantias"`.

Se ejecuta mientras el PC esté encendido y con la sesión iniciada (`pythonw.exe` no abre ninguna ventana).

## Cambiar de modelo

```powershell
$env:MODEL_ID = "otro-usuario/otro-modelo"
$env:AI_LABEL = "LABEL_1"   # solo si el modelo usa etiquetas genéricas y la de IA es la 1
uvicorn app:app --reload
```

Cualquier modelo de Hugging Face de tipo `image-classification` con etiquetas tipo «ai / fake / real / human» funciona sin tocar código.

## API

`POST /analyze` (multipart, campo `file`) devuelve JSON con `verdict`, `evidence`, `pixels.ai` (0–1) y los metadatos. `GET /health` indica si el modelo está cargado.

## Límites

- Ningún detector de píxeles es fiable al 100 %: fallan más con generadores nuevos y con imágenes muy comprimidas. Usa el porcentaje como pista, no como prueba.
- Los metadatos se pueden borrar o falsificar.
- No lee marcas de agua invisibles (p. ej. SynthID de Google).
