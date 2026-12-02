# TensorRT FP16 engines

| File | Built from | Size |
|---|---|---|
| `production_yolo26m_fp16.engine` | `models/production_yolo26m.pt` | 43 MB |
| `yolo26n_best_fp16.engine` | `models/yolo26n_best.pt` | 7 MB |

Both use the NMS-free (one-to-one) head, a fixed input of 1 x 3 x 640 x 640 (batch 1, FP16), and return up to 500 detections per image. They load like any other model file:

```python
from ultralytics import YOLO
model = YOLO("quantized_models/yolo26n_best_fp16.engine", task="detect")
results = model.predict("image.jpg", imgsz=640, conf=0.30)
```

## Accuracy and speed

The engines were scored on val_n (444 images) against the original `.pt` models, with the same input (square 640 x 640), the same thresholds (nano 0.30, YOLO26m 0.37) and the same matching rules as `evaluate.py`. Times are per image at batch 1 on an RTX 5090.

| Model | Version | Precision | Recall | F1 | mAP50-95 | End-to-end | Model alone |
|---|---|---|---|---|---|---|---|
| YOLO26m | PyTorch (FP16) | 93.7 | 94.2 | 93.9 | 72.2 | 3.52 ms | 2.81 ms |
| YOLO26m | TensorRT FP16 | 93.7 | 94.2 | 93.9 | 72.2 | 1.57 ms | 0.89 ms |
| YOLO26n | PyTorch (FP16) | 92.3 | 93.5 | 92.9 | 70.2 | 3.32 ms | 2.60 ms |
| YOLO26n | TensorRT FP16 | 92.3 | 93.5 | 92.9 | 70.2 | 1.10 ms | 0.43 ms |

Converting to TensorRT loses no accuracy.

## Where they run

A TensorRT engine is tied to the GPU type and TensorRT version it was built with. These were built on an RTX 5090 with TensorRT 11.0.0.114 and will not run on a Mac, a CPU or a different TensorRT version. On another NVIDIA machine, rebuild them with `build_fp16.py`:

```bash
cd quantized_models
cp ../models/yolo26n_best.pt yolo26n_best_fp16.pt
cp ../models/production_yolo26m.pt production_yolo26m_fp16.pt
python build_fp16.py yolo26n_best_fp16.pt production_yolo26m_fp16.pt
```

The script exports each model to an FP16 ONNX file and builds the engine with the TensorRT Python API. Ultralytics 8.4.43's own `export(format="engine")` doesn't work with TensorRT 11, which removed a call it relies on, but it is fine with TensorRT 10.
