# NIKKO Vision Sorter — camera-guided foreign-substance sorting simulator
Pure software: **Python (Colab) trains YOLOv8n → ONNX; C# (.NET + OpenCvSharp + ONNX Runtime) runs it**, tracks belt speed, predicts when each contaminant reaches the air-suction line and fires a virtual nozzle. Logs latency/FPS/misses to CSV.

![demo](docs/demo.gif)  <!-- record output_demo.mp4 -> GIF -->

## Quick start
1. Open `colab/Train_Sorter_Colab.ipynb` in Google Colab → **T4 GPU** → *Run all* (~10 min). It generates a synthetic labelled dataset, trains, exports `best.onnx`, makes `test_normal.mp4` + `test_stress.mp4`, downloads `sorter_assets.zip`.
2. Unzip the three files into this folder (next to `Program.cs`).
3. Install the .NET 8+ SDK, then:
```bash
dotnet run                                   # test_stress.mp4 (dim + faster)
dotnet run -- best.onnx test_normal.mp4      # baseline
dotnet run -- best.onnx test_stress.mp4 --loop --conf 0.5
dotnet run -- --headless                     # no window (CI / Linux without display)
python analyze_log.py                        # benchmark summary
```
Linux/macOS: change the `OpenCvSharp4.runtime.*` package in the `.csproj`.

Keys: `N` dust noise · `F` 2x belt speed · `-` / `=` confidence threshold · `ESC` quit.

## How it works
| Stage | Implementation |
|---|---|
| Capture/resize | OpenCvSharp, 320×320 |
| Detection | YOLOv8n ONNX (`stone`=0, `contaminant`=1), hand-written NMS |
| Velocity | nearest-centroid tracker, smoothed Δy/Δt in **video time** |
| Timing | `ETA = (NozzleY − y)/v − (inference latency + valve delay)`; fires when predicted position at actuation ≥ nozzle line |
| Logging | `efficiency_log.csv`, annotated `output_demo.mp4` |

## Using real footage
Film real stones/contaminants on a dark surface, label in Roboflow (YOLOv8 format, same 2 classes), replace the dataset in the notebook's step 2, keep the rest. Real videos are stretched to 320×320 — film square or crop for best accuracy.
