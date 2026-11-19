# Models

| File | What it is | Source | Licence |
|---|---|---|---|
| `yolo26n.onnx` | detector, 80 everyday classes, the stand-in for mode 3 of the demo | Ultralytics YOLO26, COCO weights, exported to ONNX with Ultralytics 8.4.52 | AGPL-3.0 |
| `yolo26n-pose.onnx` | body pose, 17 keypoints, for the raised hands | Ultralytics YOLO26, COCO weights, exported to ONNX with Ultralytics 8.4.52 | AGPL-3.0 |
| `gesture_recognizer.task` | hand gestures | Google MediaPipe | Apache-2.0 |
| `cows-n.onnx` | detector of cows seen from a drone, one class | trained here by `p4-detector/train.py`: YOLO26n weights from Ultralytics, 60 passes over 640 px tiles of `data/cows`, Ultralytics 8.4.215 | AGPL-3.0 |

The look of the drawing in the demo (coloured bones with a dark outline, marked tips) comes from the
[knot-detector](https://huggingface.co/spaces/Dariachup/knot-detector).
