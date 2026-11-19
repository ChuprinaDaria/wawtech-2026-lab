"""Make it fit: measure the detector, squeeze its numbers from 32 bits to 8, measure again.

Run it:
  uv run python p5-fit/fit.py
  uv run python p5-fit/fit.py --all          quantise every layer, the head too, and watch the boxes disappear
  uv run python p5-fit/fit.py --imgsz 480    a smaller network input
  uv run python p5-fit/fit.py --calib noise  calibrate on noise instead of photos
  uv run python p5-fit/fit.py --calib black  calibrate on black frames

It prints one table: megabytes, milliseconds, tiles per second, accuracy. The 8-bit model is saved in runs/fit.
"""
import argparse
import logging
import re
import statistics as st
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "demo"), str(ROOT / "p4-detector")]  # the detector wrapper and the tiles live there

import tiles  # noqa: E402
from worst import evaluate  # noqa: E402
from yolo_onnx import Yolo  # noqa: E402

MODEL = ROOT / "models" / "cows-n.onnx"


def calibration(kind, count, imgsz, model=MODEL):
    """The pictures the quantiser looks at to learn the range of every layer: network inputs, 1x3xHxW in 0..1."""
    if kind == "noise":
        rng = np.random.default_rng(0)
        return [rng.random((1, 3, imgsz, imgsz), dtype=np.float32) for _ in range(count)]
    if kind == "black":
        return [np.zeros((1, 3, imgsz, imgsz), np.float32) for _ in range(count)]
    yolo, out = Yolo(model, imgsz), []
    names = tiles.split()[0]
    for name in names[::max(1, len(names) * len(tiles.grid(1600, 1200)) // count)]:  # spread over the whole flight
        image = cv2.imread(str(tiles.COWS / "images" / f"{name}.jpg"))
        for x, y in tiles.grid(image.shape[1], image.shape[0]):
            net_input = yolo._letterbox(image[y:y + tiles.TILE, x:x + tiles.TILE])[0]
            out.append(np.ascontiguousarray(net_input[:, :, ::-1].transpose(2, 0, 1)[None], np.float32) / 255)
    return out[:count]


class Feed(CalibrationDataReader):
    def __init__(self, blobs, input_name):
        self.items = iter([{input_name: blob} for blob in blobs])

    def get_next(self):
        return next(self.items, None)


def head_nodes(path):
    """Names of the nodes of the last block of the network: the head, where features become boxes and scores."""
    names = [node.name for node in onnx.load(str(path)).graph.node]
    blocks = [int(m.group(1)) for m in (re.match(r"/model\.(\d+)/", name) for name in names) if m]
    return [name for name in names if blocks and name.startswith(f"/model.{max(blocks)}/")]


def quantise(src, out, blobs, whole=False):
    """Write an 8-bit copy of the model. Unless `whole`, the head stays in 32-bit floats.

    Why the head is special: one of its tensors holds box coordinates up to 640 next to scores between 0 and 1.
    Eight bits give 256 steps for the whole range, so every score lands on the same step."""
    model = onnx.load(str(src))
    logging.getLogger().setLevel(logging.ERROR)  # the library suggests an optional clean-up step on every call
    quantize_static(str(src), str(out), Feed(blobs, model.graph.input[0].name), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    nodes_to_exclude=[] if whole else head_nodes(src))
    small = onnx.load(str(out))
    if not small.metadata_props:  # class names travel in the metadata; keep them
        small.metadata_props.extend(model.metadata_props)
        onnx.save(small, str(out))
    return out


class Timed:
    """Wraps the detector and remembers how long the network took on every tile."""
    def __init__(self, model):
        self.model, self.ms = model, []

    def __call__(self, tile):
        result = self.model(tile)
        self.ms.append(result.net_ms)
        return result


def measure(path, imgsz=640, frames=None, conf=0.25):
    """Megabytes, milliseconds per tile and accuracy on the held-out frames."""
    model = Timed(Yolo(path, imgsz))
    result = evaluate(model, tiles.split()[1][:frames], conf)
    ms = st.median(model.ms[1:] or model.ms)  # the first run warms the library up
    return dict(mb=Path(path).stat().st_size / 1e6, ms=ms, tps=1000 / ms, precision=result["precision"],
                recall=result["recall"], f1=result["f1"], ap=result["ap"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--imgsz", type=int, default=640, help="network input, long side; a tile is shrunk to it")
    p.add_argument("--calib", choices=["photos", "noise", "black"], default="photos", help="what the quantiser looks at")
    p.add_argument("--calib-count", type=int, default=32)
    p.add_argument("--all", action="store_true", help="also quantise every layer, the head included")
    p.add_argument("--frames", type=int, default=None, help="held-out frames to measure on; all of them when left out")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "fit")
    a = p.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)
    blobs = calibration(a.calib, a.calib_count, a.imgsz, a.model)
    rows = [("float, 32 bit", a.model),
            ("8 bit, head in float", quantise(a.model, a.out / f"{a.model.stem}-int8.onnx", blobs))]
    if a.all:
        rows.append(("8 bit, every layer", quantise(a.model, a.out / f"{a.model.stem}-int8-all.onnx", blobs, whole=True)))

    print(f"network input {a.imgsz} px, calibrated on {len(blobs)} {a.calib}\n")
    print(f"{'':<22}{'megabytes':>10}{'ms per tile':>13}{'tiles per second':>18}{'precision':>11}{'recall':>8}{'F1':>6}{'AP':>6}")
    for label, path in rows:
        m = measure(path, a.imgsz, a.frames)
        print(f"{label:<22}{m['mb']:>10.1f}{m['ms']:>13.0f}{m['tps']:>18.1f}{m['precision']:>11.2f}{m['recall']:>8.2f}{m['f1']:>6.2f}{m['ap']:>6.2f}")
    print(f"\na frame of 1600 x 1200 is {len(tiles.grid(1600, 1200))} tiles")
    print(f"the 8-bit model: {rows[1][1]}")
    print(f"see it live, mode 3: uv run python demo/demo.py --detector {rows[1][1]}")


if __name__ == "__main__":
    main()
