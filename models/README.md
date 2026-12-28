# Aircraft detection models

KAGE LIVE does **not** ship a trained aircraft detector. Without one it uses the
built-in *heuristic contrast detector*: it finds small, compact objects that stand
out from their local background. It is fast and needs no data, but it has no idea
what an aircraft is. Expect false positives on clouds, terrain, flak, HUD markers,
and your own aircraft in third-person view (draw an *exclude zone* over it). The
UI shows the active detector in the status bar (`DET heuristic` or
`DET trained-model`).

## Using a trained model

1. Train or obtain a YOLO-format detector for aircraft. YOLOv8 and YOLO11 exports
   work. Train on your own screenshots or recordings: KAGE's recorded session frames
   are saved as JPEGs under `%LOCALAPPDATA%\KageLive\sessions\<id>\` and make good
   raw material for labelling.
2. Export it to ONNX (for example `yolo export model=best.pt format=onnx imgsz=640`).
3. Save it as `models/aircraft.onnx`, or point *Settings → Perception → ONNX model
   path* to it.
4. Leave *Detector* on `auto` (ONNX first, heuristic fallback) or set `onnx`.

Expected output layout: `(1, 4 + num_classes, N)` with `cx, cy, w, h` in input
pixels, the standard Ultralytics export. All classes are treated as
"aircraft-like" unless you restrict them in code (`OnnxYoloDetector(class_ids=...)`).

GPU: install `onnxruntime-gpu` (CUDA) or `onnxruntime-directml` instead of
`onnxruntime` to run on the GPU. KAGE picks a CUDA/DirectML provider when one is
available and the *Use GPU* setting is on, and otherwise runs on the CPU.

If the model file is missing, corrupt or incompatible, KAGE logs the reason, shows it
on the Diagnostics tab and falls back to the heuristic detector (`auto`) or to no
detection (`onnx`). It never pretends a missing model is running.
