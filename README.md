# KAGE LIVE — real-time visual flight combat instructor

KAGE LIVE watches your screen while you fly in War Thunder (or a built-in simulator),
works out what it can see, and coaches you through maneuvers. A green tactical display
shows each maneuver as a sequence of phases that respond to what is observed. You can
also show a compact coaching overlay on top of the game.

It is a *coach*, not an aimbot. KAGE reads screen pixels only. It never reads game
memory, injects code, modifies game files or sends input to the game. When observations
are insufficient, it says so and suspends guidance instead of guessing.

---

## 1. Install and run (Windows 10/11)

Requirements: Python 3.11+ (3.12 tested), about 1 GB of disk space for dependencies. A GPU
is optional; everything runs on the CPU.

```bat
install.bat                         :: creates .venv and installs requirements.txt
run.bat                             :: start the app
run.bat --demo lead_pursuit         :: start a synthetic training scenario immediately
run.bat --live --overlay            :: live screen capture with the coaching overlay
```

Manual install: `py -3.12 -m venv .venv && .venv\Scripts\pip install -r requirements.txt`,
then run `.venv\Scripts\python -m app.main`.

Other options: `--guidance` (separate always-on-top guidance window), `--learning`
(detailed explanations), `--record` (record the demo), `--tab N`,
`--smoke-test SECONDS --screenshot out.png` (automated launch check), `--debug`.

Tests: `.venv\Scripts\python -m pytest` (111 tests). Benchmark: `.venv\Scripts\python -m app.benchmark`.

### Try it without the game (2 minutes)

1. `run.bat --demo lead_pursuit`
2. Watch the **Instructor** tab. The phase bar moves from ACQUIRE to PULL LEAD to
   HOLD LEAD, the relative view shows the tracked target and the dashed *ghost*
   (recommended aim), and the plan view shows simulator ground truth with the
   recommended path.
3. In **Training control**, choose other scenarios, change the target movement
   (straight / turn / weave / climbing turn), the target speed and g, and the *student
   error*. You can also **Pause** and **Step** through the scenario frame by frame.
4. Press **● Record**, let it run, stop recording, then open **Session review**.

All synthetic content is labelled SIMULATION.

---

## 2. Using it with War Thunder

1. **Display mode:** run the game in *Windowed* or *Borderless (fullscreen window)* mode.
   Exclusive fullscreen hides the overlay and can break screen capture.
2. **Capture:** *Settings → Capture*. Pick the monitor, or *window* mode with a title
   containing `War Thunder`. Default rates: capture 15 FPS, processing 12 FPS (maximum).
3. **Source:** choose *Live screen capture* and press **Start**.
4. **Calibrate the HUD:** in *Live preview*, press **Calibrate HUD**, pick `airspeed`,
   and drag a box around the speed text (one line). Repeat for `altitude`, then use
   **Test OCR** to check. The defaults are only a guess for a 16:9 top-left HUD block.
   Until calibration, speed and altitude show *unavailable*, and energy-based maneuvers
   stay UNCERTAIN.
5. **Exclusion zones:** in third-person view your own aircraft is visible and the
   detector will track it. Pick `exclude zone` and drag a box over your aircraft. Do
   the same for the minimap or kill feed if they cause false tracks.
6. **Settings → Training:** set *Safe minimum speed* for your aircraft. If your
   crosshair is not at the screen centre, adjust *Settings → Perception → Aim reference*.
7. **Declare what the forward view cannot see:** *Threat behind me*, or *I have altitude
   advantage*. These are user declarations; KAGE cannot see behind you.

### Coaching overlay (over the game)

Turn it on with **Game overlay** in the toolbar, `--overlay`, or **Ctrl+Alt+K** in game.

- It is a separate, translucent, click-through, always-on-top desktop window docked
  over the game area. You can configure its position, size, opacity and margins under
  *Settings → Overlay*. It follows the game window in window-capture mode.
- It shows the maneuver, phase chips, the current instruction, the top caution or
  warning, airspeed/altitude, and confidence.
- **It deliberately does not draw aim or lead markers onto aircraft in the live game.**
  That would work as an aiming aid in multiplayer. Target-relative visuals (the ghost,
  the aim-vs-target dial) stay in the KAGE window, in simulation and in replay.
- It is excluded from screen capture (`SetWindowDisplayAffinity`, verified on this
  machine), so KAGE never analyses its own panel. On older Windows builds, its
  rectangle is masked from the detector instead.

**Global hotkeys** (they work while the game has focus and only control KAGE):
Ctrl+Alt+K overlay, Ctrl+Alt+P pause/resume, Ctrl+Alt+B mark burst, Ctrl+Alt+R record
(Ctrl+Alt+E if another program owns R), Ctrl+Alt+T toggle *threat behind*. The
Diagnostics tab lists which hotkeys were registered.

**Your responsibility:** check War Thunder's current rules (EULA and fair-play policy)
before using any third-party tool during multiplayer matches. Use advanced features
in test flights, custom battles, replays or the simulator.

---

## 3. What is implemented

| Area | Status |
|---|---|
| Live capture (monitor or window client area, `mss`/GDI) | Implemented. Pause/resume, rate control, handles minimised or missing windows, resolution changes and device errors (recreate plus back-off), latest-frame strategy (no backlog) |
| Asynchronous pipeline | Implemented. Capture, perception and OCR each run on their own thread; the UI polls immutable results; stale-frame detection |
| Aircraft detection | Interface plus **ONNX YOLO backend** (bring your own model, see `models/README.md`) plus a **heuristic contrast detector** fallback, clearly labelled as not a trained model |
| Tracking | Implemented. Alpha-beta filter per track, gated association, coasting, confirmation, track confidence, history |
| HUD OCR | Implemented (RapidOCR/ONNX, CPU). Calibratable regions, strict parsing, units, plausibility and continuity checks, confidence plus timestamps; uncertain readings become *unavailable* |
| State estimation | Implemented. Facts with confidence and provenance (*measured / inferred / assumed / declared / simulated*); speed/altitude/energy trends use robust Theil–Sen estimation |
| Maneuver engine | Implemented. 9 declarative JSON maneuvers; states READY / ENTRY / EXECUTION / ADAPTATION / RECOVERY / COMPLETE / UNCERTAIN; tri-state conditions; hysteresis |
| Tactical rules | Implemented. Deterministic rules with evidence, confidence, missing information and invalidating conditions; top three shown, with hysteresis |
| Maneuver visualisation | Implemented. Zoomed screen-space view with a labelled ghost, phase markers and an observed-vs-recommended aim dial; top-down/side plan view from simulator truth with forward-simulated recommended path; illustrative schematics for live data; energy, confidence and checkpoint panels |
| Coaching overlay | Implemented (coaching panel only; see above) plus an optional separate guidance window |
| Synthetic training | Implemented. Flight model, 9 scenarios, configurable target behaviour, student error, rendered camera frames analysed by the *real* pipeline, custom scenario files |
| Recording, replay and review | Implemented. SQLite plus JPEG frames; replay through the pipeline; external video files; summaries with tracking quality (ground truth in simulation) and learning points; burst marks |
| Gunnery coach | Implemented. Six lessons with animated illustrative diagrams, a textbook lead calculator with stated assumptions, and burst review |
| Local LLM phrasing | Optional, off by default. Localhost only; rephrasing only; replies that invent numbers are rejected |
| Tests and benchmark | 111 automated tests; per-component benchmark |

### Maneuvers

Lead pursuit, Lag pursuit, Sustained turn, Defensive break, Scissors, Boom and zoom, Energy
recovery, Head-on disengagement, Overshoot recovery. Each has a purpose, preconditions,
phases with instructions, reasons and checkpoints, adaptation and abort conditions,
recovery, common mistakes, uncertainty notes, a screen-guidance type, a simulator
reference controller and a schematic. They are defined in
`app/tactics/maneuver_definitions/*.json` and can be edited without touching code.

---

## 4. How it works

```
frame source (screen | simulator | replay | video)  -->  latest-frame slot (drops stale frames)
   --> pipeline thread: masks -> detector -> tracker -> state estimator (facts + confidence)
         \-> HUD OCR worker (async, ~4 Hz) ---------^
   --> maneuver engine (phase state machine) + tactical rules + explainer
   --> PipelineResult --> UI (30 Hz poll) / overlay / guidance window / session recorder
```

**Honesty rules built into the code:**

- Every value is an `ObservedValue` with confidence, timestamp and provenance. Unknown
  or low-confidence values are *unavailable*, never guessed.
- Conditions are tri-state. *Unknown* never satisfies a checkpoint. Missing required
  observations put the maneuver in UNCERTAIN (after a 0.4 s grace period), and phase
  timers freeze. Stale observations suspend guidance immediately.
- Safety aborts (for example speed below the safe minimum) are still evaluated when
  target data is missing.
- Screen motion is *apparent* motion; it includes your own rotation. KAGE never claims
  range, closure speed, 3-D velocity or a firing solution from pixels. Lead shown on
  screen is an illustrative teaching aid scaled by a setting.
- The heuristic detector's confidence is capped at 0.6, and track persistence can raise
  it by at most 25 %. Detections are "aircraft-like objects" of unknown side.
- In simulation, ground truth is used for the plan view and for scoring perception. It
  is never given to the detector.

---

## 5. Performance (measured on this machine)

Machine: 16 logical CPUs, RTX 4050 Laptop GPU (not used; CPU onnxruntime), 2560×1440
display. Run `python -m app.benchmark` to measure yours.

| Component | Median |
|---|---|
| Screen grab 2560×1440 | 33 ms (49 ms including downscale to 1280 px) |
| Synthetic frame render 1280×720 | 23 ms |
| Heuristic detector 1280×720 | 12 ms |
| Tracker / estimator / engine / rules | < 0.1 ms combined |
| HUD OCR, 3 fields (own thread, ~4 Hz) | 50–57 ms; 100 % correct on 600 rendered HUD readings after tuning |
| Maneuver view paint (in app) | about 8 ms |
| End-to-end latency (capture to result) | about 45–80 ms in simulation, 125–140 ms in live 1440p capture |
| UI event-loop gaps under full load | p99 about 90–140 ms (no freezes) |

Processing runs at about 10–11 FPS against a 12 FPS setting, because processing waits
for the next new frame. ONNX Runtime threads are capped so OCR doesn't starve the UI.

---

## 6. Limitations

- The heuristic detector is not an aircraft recogniser. In real gameplay it produces
  false tracks (terrain, clouds, UI, your own aircraft). Use exclusion zones, and train
  a real model for serious use (`models/README.md`).
- The aim reference is *assumed* (screen centre by default). War Thunder's mouse-aim
  circle and gun reticle can differ from it.
- Mixed-DPI multi-monitor setups may misplace the overlay slightly (DPI conversion uses
  the screen containing the game area).
- `mss` window capture copies what is on screen, so a window covering the game is
  captured too. A Windows Graphics Capture backend would remove that limitation.
- The synthetic flight model is generic and simple; it is not War Thunder's flight model.

## 7. Future work

Windows Graphics Capture backend; a trained aircraft detector plus a labelling workflow
from recorded sessions; target heading estimation from silhouette orientation; telemetry
sources that the game officially permits (the `extra_facts` and telemetry hooks in the
pipeline are the extension point); per-aircraft profiles (safe speed, gun ballistics);
horizon detection for attitude.

---

## 8. Project structure

```
app/
  main.py                    entry point and CLI flags
  benchmark.py               per-component benchmark
  capture/                   frame_source.py (threaded sources, latest-frame slot), screen_capture.py,
                             frame_pipeline.py (orchestrator)
  perception/                detector.py, tracker.py, hud_reader.py, state_estimator.py
  tactics/                   maneuver_engine.py, maneuver_definitions/*.json, tactical_rules.py,
                             confidence.py, explainer.py
  gunnery/                   training.py (lessons, lead calculator, burst review), diagrams.py
  training/                  flight_sim.py, scenario_generator.py (scenarios, renderer, synthetic source),
                             replay_player.py, session_review.py
  storage/                   settings.py (atomic JSON), session_store.py (SQLite + frames)
  ui/                        main_window.py, maneuver_view.py, tactical_display.py (preview/calibration),
                             overlay.py, hotkeys.py, guidance_window.py, panels.py, gunnery_view.py,
                             review_view.py, settings_dialog.py, theme.py
  common/                    models.py, mathutil.py, logging_config.py
tests/                       111 tests; data/ has a synthetic test frame and an example scenario
models/README.md             how to add a trained detector
```

Changes from the suggested layout: frame sources and the flight model are separate
modules because each is substantial, and the overlay, hotkeys, panels and gunnery/review
views are separate UI modules.

**Data:** settings, logs, `sessions.db` and recorded frames live in
`%LOCALAPPDATA%\KageLive\` (override with `KAGE_DATA_DIR`).

**Custom scenarios:** copy `tests/data/example_scenario.json`, then load it with
`app.training.scenario_generator.load_scenario_file()` and `register_scenario()`.

## 9. Troubleshooting

- **Overlay not visible over the game:** switch the game to borderless or windowed mode.
- **Speed/altitude "unavailable":** calibrate the HUD regions (one text line per box),
  then use *Test OCR*. Check units in *Settings → Perception*.
- **Window "not found":** the title substring must match the game window title
  (*Settings → Capture → List windows*).
- **Too many tracks:** add exclusion zones, raise the detection threshold, or use a
  trained model.
- **Logs:** `%LOCALAPPDATA%\KageLive\logs\kage_live.log` (also shown on the Diagnostics tab).
