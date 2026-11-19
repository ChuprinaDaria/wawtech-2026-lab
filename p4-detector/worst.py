"""Read the mistakes of the detector: three numbers, and one page with the twenty worst tiles.

Run it:
  uv run python p4-detector/worst.py
  uv run python p4-detector/worst.py --model runs/cows/cows-n.onnx --conf 0.4
  uv run python p4-detector/worst.py --model runs/whole/cows-n.onnx --no-tiles
  uv run python p4-detector/worst.py --model runs/random/cows-n.onnx --split random

It checks the model on the held-out frames, prints what it found, missed and invented, and saves the page
as runs/worst.png. On the page: mint is a cow that was found, pink a cow that was missed, yellow a box with
no cow under it.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demo"))  # the detector wrapper lives with the stage demo

import tiles  # noqa: E402
from score import average_precision, match, prf  # noqa: E402
from yolo_onnx import FLOOR, Yolo  # noqa: E402

MINT, PINK, YELLOW, INK, PAPER = (185, 254, 2), (170, 0, 255), (0, 220, 255), (44, 10, 23), (251, 253, 253)  # BGR


def detect_whole(model, image, conf):
    """One run on the whole frame, squeezed to the network input: what a model trained without tiles expects."""
    result = model(image)
    keep = result.scores >= conf
    return result.boxes[keep], result.scores[keep]


def evaluate(model, names=None, conf=0.25, tiled=True):
    """Run the model over the frames, tile by tile unless told otherwise, and compare with the labels.

    Returns the counts, precision, recall, F1 at this threshold, the average precision over all thresholds,
    and for every frame what was found, missed and invented."""
    names = names or tiles.split()[1]
    frames, all_scores, all_hits, n_truth = [], [], [], 0
    for name in names:
        image = cv2.imread(str(tiles.COWS / "images" / f"{name}.jpg"))
        h, w = image.shape[:2]
        truth = tiles.read_boxes(tiles.COWS / "labels" / f"{name}.txt", w, h)[:, 1:]
        boxes, scores = tiles.detect_tiled(model, image, conf=FLOOR) if tiled else detect_whole(model, image, FLOOR)
        hit, _ = match(boxes, scores, truth)
        all_scores += scores.tolist()
        all_hits += hit.tolist()
        n_truth += len(truth)
        sure = scores >= conf
        hit, found = match(boxes[sure], scores[sure], truth)
        frames.append(dict(name=name, image=image, truth=truth, found=found, boxes=boxes[sure], hit=hit))
    tp = sum(int(f["hit"].sum()) for f in frames)
    fp = sum(int((~f["hit"]).sum()) for f in frames)
    fn = sum(int((~f["found"]).sum()) for f in frames)
    precision, recall, f1 = prf(tp, fp, fn)
    return dict(tp=tp, fp=fp, fn=fn, precision=precision, recall=recall, f1=f1,
                ap=average_precision(all_scores, all_hits, n_truth), conf=conf, frames=frames)


def worst_tiles(frames, n=20):
    """The n tiles with the most mistakes: (mistakes, frame, x, y), worst first."""
    out = []
    for f in frames:
        h, w = f["image"].shape[:2]
        missed, false = f["truth"][~f["found"]], f["boxes"][~f["hit"]]
        centres = np.concatenate([missed, false]).reshape(-1, 4)
        cx, cy = (centres[:, 0] + centres[:, 2]) / 2, (centres[:, 1] + centres[:, 3]) / 2
        for x, y in tiles.grid(w, h):
            inside = (cx >= x) & (cx < x + tiles.TILE) & (cy >= y) & (cy < y + tiles.TILE)
            out.append((int(inside.sum()), f, x, y))
    out.sort(key=lambda t: -t[0])
    return out[:n]


def page(result, cell=400, cols=5):
    """One picture: the counts on top, the worst tiles below."""
    picked = worst_tiles(result["frames"])
    rows = -(-len(picked) // cols)
    head = 110
    sheet = np.full((head + rows * cell, cols * cell, 3), PAPER, np.uint8)
    lines = (f"found {result['tp']}   missed {result['fn']}   false alarms {result['fp']}   at confidence {result['conf']:.2f}",
             f"precision {result['precision']:.2f}   recall {result['recall']:.2f}   F1 {result['f1']:.2f}   "
             f"average precision {result['ap']:.2f}      mint found, pink missed, yellow false alarm")
    for i, text in enumerate(lines):
        cv2.putText(sheet, text, (20, 42 + 44 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, INK, 2, cv2.LINE_AA)
    for i, (mistakes, f, x, y) in enumerate(picked):
        tile = f["image"][y:y + tiles.TILE, x:x + tiles.TILE].copy()
        for boxes, colour in ((f["truth"][f["found"]], MINT), (f["truth"][~f["found"]], PINK), (f["boxes"][~f["hit"]], YELLOW)):
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(tile, (round(x1 - x), round(y1 - y)), (round(x2 - x), round(y2 - y)), colour, 2)
        tile = cv2.resize(tile, (cell, cell))
        label = f"{f['name']}  {mistakes} mistakes"
        cv2.rectangle(tile, (0, 0), (cell, 26), INK, -1)
        cv2.putText(tile, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, PAPER, 1, cv2.LINE_AA)
        r, c = divmod(i, cols)
        sheet[head + r * cell:head + (r + 1) * cell, c * cell:(c + 1) * cell] = tile
    return sheet


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, default=ROOT / "models" / "cows-n.onnx")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    p.add_argument("--no-tiles", action="store_true", help="run once on the whole frame squeezed to 640 px")
    p.add_argument("--split", choices=["order", "random"], default="order",
                   help="which sixteen photos count as held out: the last of the flight, or the random ones")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "worst.png")
    a = p.parse_args(argv)

    result = evaluate(Yolo(a.model), tiles.split(a.split)[1], a.conf, tiled=not a.no_tiles)
    how = "the whole frame squeezed to 640 px" if a.no_tiles else "tile by tile"
    print(f"{len(result['frames'])} held-out frames, {how}, confidence threshold {a.conf}")
    print(f"found {result['tp']}, missed {result['fn']}, false alarms {result['fp']}")
    print(f"precision {result['precision']:.2f}  recall {result['recall']:.2f}  F1 {result['f1']:.2f}  "
          f"average precision {result['ap']:.2f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), page(result))
    print("the twenty worst tiles:", a.out)


if __name__ == "__main__":
    main()
