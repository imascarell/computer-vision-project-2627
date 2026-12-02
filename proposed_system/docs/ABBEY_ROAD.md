# Abbey Road operating guide

The hybrid method combines foreground detection from a reference background with pretrained YOLO detections. It tracks pedestrians and counts confirmed crossings of the lane divider in each direction. For installation, model weights, the live command and the test suite, see the [Abbey Road README](../README.md).

## Review the live background

In hybrid and background modes, a new calibration samples the camera every two seconds for three minutes, collecting up to 90 frames. The median of these frames becomes the reference. Use `--show-camera` or `--show` to review the preview before starting the count. In headless mode, the application accepts the global median automatically.

Add `--background-sample-seconds 1` to collect up to 180 frames over the same three minutes. A shorter interval can capture brief gaps in traffic. If a patch is still occupied in most samples, select clearer frames for that region with **R**.

| Key in the background preview | Action |
| --- | --- |
| **Enter** | Accept the preview and start counting. |
| **V** | Toggle the variation overlay. Stronger orange shows where more samples differ in brightness from the current estimate. |
| **F** | Try OpenCV MOG2, a statistical background model, in regions that still use the global median. Its short history gives pavement revealed late in calibration a chance to appear in the estimate. |
| **R** | Review each region. Press **A** or **D** to browse the samples and **Space** to mark or unmark a clear frame. **Enter** uses the median of the marked frames. **F** chooses MOG2 for that region, **G** uses the global median and **X** excludes the region. |
| **H** | Drag a rectangle around a small patch that remained hidden. Press **Enter** to confirm or **C** to cancel. |
| **U** | Restore the global median and clear manual exclusions. |
| **Q** or **Esc** | Cancel before the count starts. |

People waiting in one place or vehicles stopped in a queue can become part of the estimated background. The variation overlay can highlight wet-road reflections. A stationary object can stay unmarked if its brightness remains stable. If the surface was visible briefly, use **R** to select clear samples of that region. If a patch stayed hidden throughout sampling, use **H** or supply a clean reference of the same view and lighting with `--background "path/to/background.png"`. Exclusions affect the foreground mask and the area eligible for counting, and the run summary records them. A supplied reference skips sampling in hybrid and background modes. The YOLO-only and MOG2 modes start without the three-minute calibration.

## Read the live view

| Key during analysis | Action |
| --- | --- |
| **M** | Toggle the window showing the estimated background and the cleaned foreground mask. It is available in hybrid, background and MOG2 modes. |
| **D** | Toggle track IDs, trajectories, available detection scores and scene regions. |
| **Q** or **Esc** | Finish and save the run. |

White pixels in the mask mark changes from the reference. YOLO can show a person standing still even if their foreground mask is black. The standard hybrid view groups cars, buses and lorries under `vehicle`. Press **D** to see individual YOLO classes and silhouettes from the foreground mask. Amber labels such as `person?` identify accepted YOLO detections with a score below 0.50. `person (rider?)` indicates an ambiguous association with a bicycle or motorcycle.

The yellow segment follows the lane divider and extends beyond the zebra crossing. The tracker estimates foot position from the bottom centre of the detection box. It counts a confirmed change of side within the eligible area. Use **D** to follow the same track ID on both sides. A person can remain visible outside the counting area. Returning to the area alone does not count as a crossing. Recognised riders are excluded from the pedestrian totals.

## Check saved results and FPS

Use a new output directory for each run. After pressing **Q**, open the files below.

| File | What to check |
| --- | --- |
| `eventos.csv` | Find rows with `event_type=crossing`. Each includes a timestamp, track ID, line and direction. |
| `intervalos.csv` | Check the count by time interval and direction and the number of frames eligible for counting. |
| `resumen.json` | Check crossing totals, the selected device and fallback reason, frame rates, dropped frames and any pauses. Live runs record background preparation when performed. |

For a manual check, note the direction and approximate time of a visible pedestrian crossing, then look for the matching event. Try a short interval with few people first and check a busy interval separately.

- **Camera FPS** is the rate of incoming live frames. See `live.arrival_fps`.
- **Analysis FPS** is the rate while the application detects, tracks and counts. See `analysis_fps`.
- **System FPS** is the average number of frames the analysis loop completes per second, including time spent waiting for video, analysing frames, drawing the view and handling the controls. It appears after the first completed frame and is saved as `system_fps`.
- The summary also retains `elapsed_fps`, which includes setup and cleanup around the loop.

If capture is faster than processing, the live queue discards older frames to keep the view current. If the analysis window is waiting for new frames, it shows **Waiting for live video** on the last image. Press **Q** to finish and save the counts even while it is waiting. The summary records how often decoded frames arrived more than 0.9 seconds apart (`live.source_gaps`) and the longest measured interval (`live.max_source_interval_s`). Live mode retains frames in memory and saves numeric results. File analysis can also write `anotado.mp4` and `montaje.jpg`.

## Limitations

| Condition | Effect and practical check |
| --- | --- |
| **Low light or night** | The supplied configuration is for a daylight view. Distant pedestrians are harder to distinguish at night. Headlights, reflections and shadows can create foreground candidates, and large exposure changes can pause counting. Rebuild the background in comparable light and compare a short interval with a manual count before interpreting the results. |
| **Stationary people and vehicles** | The initial median can retain a person or vehicle that stays in one place. Inspect the preview and use clear samples or exclude the hidden patch. YOLO may still detect a stationary person. A crossing needs a confirmed change of side. |
| **Crowds and occlusion** | The pole, vehicles and overlapping people can hide feet or break a track. A detection gap longer than 0.7 seconds ends that track in this profile. A person may receive a new ID, a crossing may be missed, and a rider may briefly be counted as a pedestrian when the vehicle is hidden. |
| **Temporary roadworks sign** | In this Abbey Road view, YOLO sometimes labels the triangular sign as a person. The hybrid and YOLO modes check for a bright triangle before discarding a person box that fits the sign or its stand. A pedestrian covering the triangle can still be detected. Glare, partial occlusion and changes of camera angle can affect this check. Remove or update `detector.roadworks_sign` in the scene configuration if the sign moves. |
| **Camera movement or resolution change** | The supplied regions and line are in pixels for a specific 1920 × 1080 view. Compare the picture with the dark pole in the left foreground and the white wall on the right. Update the geometry for a moved or resized camera. |
| **Stream interruption** | A gap can reset active tracks. Check the dropped-frame and reconnection counters in `resumen.json` and note interruptions when comparing totals. |

## Analyse a recording

Use an authorised recording and a separate reference clip with the same view, resolution and lighting. Run both commands from the repository root with the environment active.

```sh
python -m proposed_system.signaflow reconstruct --video "path/to/reference-clip.mp4" --config proposed_system/configs/abbey_road.json --output output/reference
python -m proposed_system.signaflow analyse --show --method hybrid --video "path/to/recording.mp4" --background output/reference/background.png --config proposed_system/configs/abbey_road.json --output output/recording
```

Inspect `output/reference/background.png` before analysing the recording. Keep `--show` enabled to include **System FPS** in `output/recording/anotado.mp4`. Compare the resulting `eventos.csv` against your manual observations and inspect the annotated video. For a different fixed camera, prepare a configuration with its own image size, regions and counting line and pass it to both commands.

## Coursework and access adapter

- The temporal median follows Topic 5. Selecting clear samples per region is an extension in this implementation. Frame differencing and morphological cleaning use techniques from Labs 3 and 5. Lab 5 B.3–B.4 covers MOG2 and shadow rejection, and D.1–D.2 covers the Kalman filter used for tracking.
- The pretrained YOLO detector extends the classical method by identifying road users, including stationary people. The tracker combines those detections with eligible foreground candidates.
- [after_access.py](../after_access.py) provides an optional adapter that starts analysis after a decoder returns `GRANTED`. Its tests exercise the decoder-to-analysis call. The Abbey Road command runs independently. Connecting the main webcam application to this adapter is a separate integration step.
