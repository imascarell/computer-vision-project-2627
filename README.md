# Proyecto final — Visión por Ordenador I

iMAT, ICAI · curso 2026/27 · Grupo B · [English version](README.en.md)

Proyecto académico sin ánimo de lucro, realizado por estudiantes de iMAT para la asignatura Visión por Ordenador I en ICAI, Universidad Pontificia Comillas.

<p align="center"><img src="docs/figuras/portada-abbey-road.png" alt="Los Beatles cruzando el paso de cebra de Abbey Road" width="560"></p>

La fotografía de la portada de *Abbey Road* (1969) es de Iain Macmillan. [Ver portada oficial](https://www.thebeatles.com/abbey-road) · [Crédito de la fotografía](https://www.thebeatles.com/abbey-road-anniversary-editions-out-now).

Sistema de visión en tiempo real formado por dos bloques.

1. **Sistema de seguridad.** El usuario desbloquea el sistema haciendo ante la webcam 5 signos estáticos del alfabeto dactilológico de la LSE, la clave **C-U-B-I-L**. Un sexto signo, el **puño (A)**, borra el último signo confirmado. Usa visión clásica y ML clásico (segmentación por color, resta de fondo, features geométricas y HOG, k-NN con rechazo), sin deep learning. Detalles en [`security/README.md`](security/README.md).
2. **Sistema propuesto (Abbey Road).** Analiza el directo de la cámara pública del paso de cebra de Abbey Road, en Londres. El sistema estima el fondo de la escena, detecta los cambios con OpenCV, reconoce peatones y vehículos con YOLO11n, sigue a los posibles peatones y cuenta los cruces confirmados en cada sentido del tramo visible del eje de la calzada. Detalles en [`proposed_system/README.md`](proposed_system/README.md).

Tras un acceso correcto, el sistema de seguridad lanza Abbey Road automáticamente. Cada bloque también puede arrancarse por separado.

## Estructura

```
.
├── calibration/          # Calibración de la webcam (patrón, fotos y calib.npz)
├── security/             # Sistema de seguridad (README propio)
│   ├── demo.py           # Demo en directo: webcam -> signos -> veredicto
│   ├── data/             # Dataset de signos y modelo k-NN entrenado
│   └── results/          # Intentos y FPS de las pruebas
├── proposed_system/      # Sistema propuesto: Abbey Road (README propio)
│   ├── signaflow/        # Captura, fondo, detección, seguimiento y pantalla
│   ├── configs/          # Geometría de la escena (línea de conteo y zonas)
│   ├── docs/ABBEY_ROAD.md  # Guía de uso: teclas, resultados y FPS
│   └── tests/            # Pruebas automáticas
├── docs/                 # Plan del sistema de seguridad y figuras del informe
├── requirements.txt      # Dependencias Python del proyecto completo
└── README.md
```

## Instalación

Prepara el entorno desde la **raíz del repositorio** con **Python 3.12**. Basta un entorno virtual para los dos bloques.

**macOS · Terminal**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows · Símbolo del sistema**

```bat
py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

Abbey Road necesita además:

- **FFmpeg** para leer el directo. En macOS, ejecuta `brew install ffmpeg`. En Windows, ejecuta `winget install --id Gyan.FFmpeg -e`, abre otra terminal y vuelve a activar el entorno. El archivo principal ya instala Streamlink. Comprueba ambos programas con `streamlink --version` y `ffmpeg -version`.
- **Los pesos de YOLO11n** en `proposed_system/models/yolo11n.pt`. Los comandos de descarga y la suma de comprobación están en [`proposed_system/README.md`](proposed_system/README.md#yolo11n-weights).

Para la demo de seguridad, usa la webcam con la que se hizo la calibración y se grabó el dataset de signos. Con `--device auto`, Abbey Road ejecuta YOLO en la GPU NVIDIA si PyTorch detecta CUDA, en la GPU de Apple si detecta MPS o en la CPU si ninguna está disponible.

**Aviso:** al conceder el acceso, `security/demo.py` lanza Abbey Road dentro del mismo programa. Por eso la demo se ejecuta con el entorno virtual de esta sección activo, el que tiene instaladas las dependencias de los dos bloques, y no instala nada por su cuenta. Si falta alguna dependencia o los pesos de YOLO11n, tras ACCESO CONCEDIDO aparece una línea `SignaFlow: ...` y el programa termina. Para usar solo la seguridad, añade `--no-flow`.

## Ejecutar cada bloque por separado

Sistema de seguridad (desde `security/`, con el entorno activo):

```sh
python demo.py --half 14                      # webcam; al dar GRANTED lanza Abbey Road y, al terminar, se cierra
python demo.py --half 14 --weights RUTA.pt    # igual, con los pesos YOLO11n en otra ruta
python demo.py --half 14 --output CARPETA     # carpeta de resultados del tracker (por defecto output/abbey)
python demo.py --half 14 --no-flow            # solo seguridad, sin lanzar Abbey Road
```

En Windows, con el repositorio dentro de una carpeta sincronizada con OneDrive, el tracker terminó con `[WinError 5] Acceso denegado` al borrar `.analisis-en-curso` en la carpeta de salida. Usa `--output` con una carpeta fuera de OneDrive.

Abbey Road (desde la raíz):

```sh
python -m proposed_system.signaflow analyse --live --show-camera --method hybrid --device auto --video "https://www.earthcam.com/world/england/london/abbeyroad/?cam=abbeyroad_uk" --config proposed_system/configs/abbey_road.json --output output/abbey
```

Para seguridad, pulsa **B** con la región de interés vacía y **P** con la palma sobre el cuadrado cian. Haz los signos **C, U, B, I, L** para ver el resultado del acceso.

Para Abbey Road, espera tres minutos mientras se estima el fondo y pulsa **Enter** para aceptar la vista previa. En SignaFlow, la máscara empieza oculta. **M** muestra u oculta el fondo y la máscara, **D** muestra el detalle del seguimiento y **Q** termina y guarda los resultados.

## Comprobar la instalación

Ninguna de estas pruebas necesita cámara ni conexión. Todas deben terminar en `OK` o `TODO OK`.

```sh
python -m unittest discover -s proposed_system/tests
cd security
python test_decoder.py
```

## Resultados

**Sistema de seguridad** (v2 con 6 clases, serie A, 1/12/2026). El detalle y el criterio de exclusión están en el [registro de pruebas](security/results/v2/LEEME.md).

| Métrica | Resultado |
|---|---|
| FRR | 0 / 9 = 0,0 % |
| FAR | 0 / 10 = 0,0 % (cota superior al 95 % ~30 %) |
| Tiempo medio de introducción | 8,2 s (mín. 6,9, máx. 15,6) |
| Correcciones con el puño (serie B) | 10 de 10 llegan a `GRANTED` |
| FPS medios | 25,0 (limitado por la webcam, 3,0 ms de procesado por frame) |

**Abbey Road.** El directo guarda los resultados en la carpeta indicada por `--output`.

| Fichero | Contenido |
|---|---|
| `resumen.json` | Cruces por sentido y FPS de cámara, análisis y sistema |
| `eventos.csv` | Cada cruce con su tiempo desde el inicio del análisis, el ID de seguimiento y el sentido |
| `intervalos.csv` | Cruces por intervalo de tiempo |

## Limitaciones

- **Seguridad:** el modelo depende de la sesión, así que el dataset debe grabarse con la luz, el fondo y la cámara de la demo. El fondo debe ser plano y uniforme, con pocos objetos y sin sombras dentro de la región de interés, con luz estable y de un color claramente distinto al de la piel: con `--half 14`, a más de 14 niveles de Cr o de Cb (detalle en [`security/README.md`](security/README.md)). La pareja de signos más parecida es U↔I.
- **Abbey Road:** las personas que cruzan muy juntas pueden quedar en una sola detección y contarse como una. Si pasan más de 0,7 s sin una nueva detección asociada, se pierde el seguimiento de ese peatón. De noche, con lluvia o con sombras fuertes aparecen reflejos y cambios que no son peatones.

La lista completa está en el README de cada bloque.

## Documentación

| Documento | Contenido |
|---|---|
| [`security/README.md`](security/README.md) | Cámara, segmentación, clasificador, decodificador, pruebas y métricas |
| [`docs/PLAN_SISTEMA_SEGURIDAD.md`](docs/PLAN_SISTEMA_SEGURIDAD.md) | Plan de trabajo del sistema de seguridad |
| [`proposed_system/README.md`](proposed_system/README.md) | Instalación y ejecución de Abbey Road (en inglés) |
| [`proposed_system/docs/ABBEY_ROAD.md`](proposed_system/docs/ABBEY_ROAD.md) | Revisión del fondo, teclas, resultados y FPS (en inglés) |
| [README anterior](docs/archivo/README-anterior.md) | Copia de la portada original del repositorio |
