# Final project — Computer Vision I

iMAT, ICAI · 2026/27 · Group B · [Versión en español](README.md)

Non-commercial university coursework by iMAT students for Computer Vision I at ICAI, Universidad Pontificia Comillas.

<p align="center"><img src="docs/figuras/portada-abbey-road.png" alt="The Beatles walking across the zebra crossing on Abbey Road" width="560"></p>

Iain Macmillan took the photograph for the *Abbey Road* album cover (1969). [View the official cover](https://www.thebeatles.com/abbey-road) · [Photography credit](https://www.thebeatles.com/abbey-road-anniversary-editions-out-now).

A real-time vision system with two modules.

1. **Security system.** The user unlocks the system by making 5 static signs from the Spanish Sign Language (LSE) fingerspelling alphabet in front of the webcam. The key is **C-U-B-I-L**. A sixth sign, the **fist (A)**, erases the last confirmed sign. It uses classical computer vision and classical machine learning (colour segmentation, background subtraction, geometric and HOG features, k-NN with rejection) and no deep learning. See [`security/README.md`](security/README.md) for details (in Spanish).
2. **Proposed system (Abbey Road).** Analyses the public camera feed at the Abbey Road zebra crossing in London. The system estimates the background of the scene, finds changes with OpenCV, recognises pedestrians and vehicles with YOLO11n, tracks pedestrian candidates and counts confirmed crossings of the visible centre line in each direction. See [`proposed_system/README.md`](proposed_system/README.md) for details.

After a successful sign sequence, the security module launches Abbey Road automatically. Each module can also be started on its own.

## Structure

```
.
├── calibration/          # Webcam calibration (pattern, photos and calib.npz)
├── security/             # Security system (own README, in Spanish)
│   ├── demo.py           # Live demo: webcam -> signs -> verdict
│   ├── data/             # Sign dataset and trained k-NN model
│   └── results/          # Attempts and FPS from the tests
├── proposed_system/      # Proposed system: Abbey Road (own README)
│   ├── signaflow/        # Capture, background, detection, tracking and display
│   ├── configs/          # Scene geometry (counting line and areas)
│   ├── docs/ABBEY_ROAD.md  # Operating guide: keys, results and FPS
│   └── tests/            # Automated tests
├── docs/                 # Security system plan and report figures
├── requirements.txt      # Python dependencies for the whole project
└── README.md
```

## Installation

Set up the environment from the **root of the repository** with **Python 3.12**. One virtual environment covers both parts.

**macOS · Terminal**

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows · Command Prompt**

```bat
py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

Abbey Road also needs:

- **FFmpeg** to read the live feed. On macOS, run `brew install ffmpeg`. On Windows, run `winget install --id Gyan.FFmpeg -e`, open a new terminal and reactivate the environment. The root requirements file installs Streamlink. Check both tools with `streamlink --version` and `ffmpeg -version`.
- **The YOLO11n weights** saved as `proposed_system/models/yolo11n.pt`. The download commands and the checksum are in [`proposed_system/README.md`](proposed_system/README.md#yolo11n-weights).

For the security demo, use the webcam associated with the calibration and recorded sign dataset. With `--device auto`, Abbey Road runs YOLO on an NVIDIA GPU if PyTorch detects CUDA, on an Apple GPU if it detects MPS, or on the CPU if neither is available.

## Run each part on its own

Security system (from `security/`):

```sh
python demo.py            # webcam demo without starting Abbey Road
```

Abbey Road (from the root):

```sh
python -m proposed_system.signaflow analyse --live --show-camera --method hybrid --device auto --video "https://www.earthcam.com/world/england/london/abbeyroad/?cam=abbeyroad_uk" --config proposed_system/configs/abbey_road.json --output output/abbey
```

For security, press **B** with the region of interest empty, then **P** with your palm over the cyan square. Enter **C, U, B, I, L** to see the access result.

For Abbey Road, wait three minutes while it estimates the background and press **Enter** to accept the preview. The mask starts hidden in SignaFlow. **M** opens or hides the background and mask, **D** shows track details, and **Q** finishes and saves the results.

## Check the installation

None of these checks needs a camera or a network connection. Each one should end with `OK` or `TODO OK`.

```sh
python -m unittest discover -s proposed_system/tests
cd security
python test_decoder.py
```

## Results

**Security system** (version 2 with 6 classes, series A, 1 December 2026). The full results and the exclusion criterion are in [test records](security/results/v2/LEEME.md).

| Metric | Result |
|---|---|
| False rejection rate | 0 / 9 = 0.0 % |
| False acceptance rate | 0 / 10 = 0.0 % (95 % upper bound about 30 %) |
| Mean entry time | 8.2 s (min 6.9, max 15.6) |
| Corrections with the fist (series B) | 10 out of 10 reach `GRANTED` |
| Mean FPS | 25.0 (limited by the webcam, 3.0 ms of processing per frame) |

**Abbey Road.** Live analysis saves these files in the folder specified by `--output`.

| File | Contents |
|---|---|
| `resumen.json` | Crossings per direction and camera, analysis and system FPS |
| `eventos.csv` | Each crossing with its time relative to the start of analysis, the track ID and the direction |
| `intervalos.csv` | Crossings per time interval |

## Limitations

- **Security:** the model depends on the session, so the dataset must be recorded with the lighting, background and camera used in the demo. The most similar pair of signs is U and I.
- **Abbey Road:** people crossing very close together can merge into a single detection and be counted as one. A track expires after 0.7 seconds without a matching detection. At night, in the rain or with strong shadows, reflections and other changes can appear that are not pedestrians.

Each part's README lists all of its limitations.

## Documentation

| Document | Contents |
|---|---|
| [`security/README.md`](security/README.md) | Camera, segmentation, classifier, decoder, tests and metrics (in Spanish) |
| [`docs/PLAN_SISTEMA_SEGURIDAD.md`](docs/PLAN_SISTEMA_SEGURIDAD.md) | Security system work plan (in Spanish) |
| [`proposed_system/README.md`](proposed_system/README.md) | Abbey Road installation and launch |
| [`proposed_system/docs/ABBEY_ROAD.md`](proposed_system/docs/ABBEY_ROAD.md) | Background review, keys, results and FPS |
| [Previous README](docs/archivo/README-anterior.md) | Archived copy of the original project README (in Spanish) |
