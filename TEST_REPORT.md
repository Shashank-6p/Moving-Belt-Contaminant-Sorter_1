# Test Report
Fill the `___` from `python analyze_log.py` after each run (`dotnet run -- --headless best.onnx <video> [--conf x]`).

## Environment
CPU: ___ · OS: ___ · .NET: ___ · Model: YOLOv8n 320px ONNX (synthetic-trained) · Date: ___

## Benchmarks
| Scenario | Video | Mean infer (ms) | p95 (ms) | Loop FPS | Fires | Missed ejections |
|---|---|---|---|---|---|---|
| Baseline | test_normal.mp4 | ___ | ___ | ___ | ___ | ___ |
| Stress 1: dim + noise (`N`) | test_stress.mp4 | ___ | ___ | ___ | ___ | ___ |
| Stress 2: 2x speed (`F`) | test_normal.mp4 | ___ | ___ | ___ | ___ | ___ |
| Stress 1 @ conf 0.65 vs 0.55 vs 0.45 | test_stress.mp4 | ___ | ___ | ___ | ___ | ___ |

## Bugs found & fixed
| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | Fast objects skipped the ±14 px trigger band | Fixed-band trigger + large per-frame displacement | Predictive trigger: fire if `y + v·(latency+valve delay) ≥ nozzleY` |
| 2 | 2x mode didn't change measured speed | Speed used wall-clock time | Use video timestamps (`PosFrames/fps`) |
| 3 | Dust noise only brightened frames | `Randn` mean 0 on 8-bit saturates negatives | Mean 14, then subtract 14 |
| ___ | ___ | ___ | ___ |

## Known limitations
Synthetic training data → expect a domain gap on real footage; single-lane tracking; valve model is a fixed delay.
