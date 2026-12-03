# Abbey Road pedestrian counter

The Abbey Road module analyses a public camera feed and counts pedestrians crossing the centre line of the road. It estimates the background from the camera, finds changes using OpenCV and uses YOLO11n to recognise pedestrians and vehicles. The counter reports crossings in each direction.

## Structure

| Path | Purpose |
| --- | --- |
| `signaflow/` | Camera input, background estimation, detection, tracking and display. |
| `configs/abbey_road.json` | Image size, counting line, analysis areas and detector settings for this view. |
| `tests/` | Automated checks for background preparation, detections, tracking and counting. |
| `requirements-flow.txt` | NumPy and OpenCV for classical image processing. |
| `requirements-yolo.txt` | The hybrid mode dependencies. Includes the OpenCV and NumPy requirements. |
| `models/` | Local directory for the YOLO11n weights. Create it during setup. |
| `after_access.py` | Adapter for a future handover from the sign-recognition module. |

## Installation

Run all commands from the **root of the team repository**. Use **Python 3.12**. An existing compatible virtual environment can be reused. Otherwise, create `.venv` once and activate it again when opening a new terminal.

**macOS · Terminal**

```sh
if [ ! -x .venv/bin/python ]; then python3.12 -m venv .venv; fi
source .venv/bin/activate
```

**Windows · Command Prompt**

```bat
if not exist .venv\Scripts\python.exe py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
```

Install the Python dependencies for the full project, including the hybrid demo and Streamlink.

```sh
python -m pip install -r requirements.txt
```

For a local video, you can use a smaller installation. Choose `proposed_system/requirements-flow.txt` for `--method background` or `--method mog2`, or `proposed_system/requirements-yolo.txt` for the hybrid method.

### Live camera tools

The EarthCam feed uses **Streamlink** and the **FFmpeg** executable. With Homebrew on macOS, run `brew install ffmpeg`. With WinGet on Windows, run the following, reopen Command Prompt and reactivate the environment.

```bat
winget install --id Gyan.FFmpeg -e
```

Check that `streamlink --version` and `ffmpeg -version` both work in the terminal you use to launch the demo. [Streamlink installation](https://streamlink.github.io/install.html) · [FFmpeg downloads](https://ffmpeg.org/download.html)

### YOLO11n weights

Save the pretrained model as `proposed_system/models/yolo11n.pt`. If you already have this file elsewhere, add `--weights "path/to/yolo11n.pt"` to the launch command. [Official YOLO11n release asset](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) · [YOLO11 models](https://docs.ultralytics.com/models/yolo11/)

**macOS · Terminal**

```sh
mkdir -p proposed_system/models
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o proposed_system/models/yolo11n.pt
```

**Windows · Command Prompt**

```bat
if not exist proposed_system\models mkdir proposed_system\models
curl.exe -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o proposed_system/models/yolo11n.pt
```

The expected SHA-256 checksum is `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1`.

## Run the live demo

The same command works on macOS and Windows. For YOLO, `--device auto` tries an NVIDIA GPU (CUDA), then an Apple GPU (MPS), then the CPU. Use `--device cuda`, `--device mps` or `--device cpu` to request a specific device. Omitting the option selects the CPU.

On Windows with an NVIDIA GPU, use a compatible driver and a CUDA-enabled PyTorch build matching the versions in `proposed_system/requirements-yolo.txt`. Run `python -c "import torch; print(torch.cuda.is_available())"` in the project environment to check that PyTorch can see the GPU. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

After a run, the `device` field in `resumen.json` shows where YOLO ran (`cuda:0`, `mps` or `cpu`). If the requested GPU is unavailable or inference has to retry on the CPU, `fallback` records the reason.

```sh
python -m proposed_system.signaflow analyse --live --show-camera --method hybrid --device auto --video "https://www.earthcam.com/world/england/london/abbeyroad/?cam=abbeyroad_uk" --config proposed_system/configs/abbey_road.json --output output/abbey
```

1. Allow three minutes for the camera to collect samples for the background.
2. Inspect the preview. Press **Enter** to accept it, **F** to try OpenCV MOG2 or **R** to review individual areas. If a car or a person still covers part of the preview, see the [background controls](docs/ABBEY_ROAD.md#review-the-live-background).
3. Check that the **SignaFlow** window shows the yellow counting line, detection boxes and the three FPS figures. Press **M** to open or hide the foreground mask, and **D** to inspect individual classes, silhouettes and trajectories. Use `--show` to start with the mask visible.
4. Watch a pedestrian cross the line and check the counter for their direction. A quiet street can produce zero crossing events. Press **Q** or **Esc** to finish and open `output/abbey/resumen.json`. Use a different output path to keep earlier runs.

**Camera FPS** is the rate of incoming live frames. **Analysis FPS** is the rate of detection, tracking and counting. **System FPS** is the overall rate you see in the window, including time spent waiting for the camera and drawing the results. The [operating guide](docs/ABBEY_ROAD.md) explains the display, the saved counts and how to run an authorised recording.

Add `--background-sample-seconds 1` to sample once per second during the three-minute calibration. For a bounded check, add `--max-frames 120` to stop after analysing 120 frames following background preparation.

## Check the installation

These commands check the entry point and run the test suite. A successful suite ends with `OK`.

```sh
python -m proposed_system.signaflow analyse --help
python -m unittest discover -s proposed_system/tests -v
```

The live command runs Abbey Road independently. The access adapter has automated tests for starting analysis once on a successful grant. Connecting that adapter to the team's webcam interface is a separate integration step.

## Limitations

- **Low light and glare.** At dusk or at night, distant pedestrians may be hard to distinguish. Headlamps, reflections on wet roads and strong shadows can also produce spurious motion. Rebuild the background when the lighting has changed substantially.
- **Stationary people and traffic.** A person or a stopped vehicle occupying the same pixels through most of calibration can become part of the reference. YOLO can still label a visible stationary object. For the foreground mask, choose clear samples by area, or use a clean reference of the same view and lighting.
- **Occlusion and groups.** People crossing together or between vehicles can merge into one detection or lose their track ID. A crossing needs confirmed positions on both sides of the visible line, so some crossings can be missed.
- **Camera geometry and interruptions.** The configuration matches one fixed 1920 × 1080 camera view. A changed crop, camera position or resolution requires updated geometry. Interruptions and discarded frames reduce the observations available to the tracker.
