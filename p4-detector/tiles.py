"""Tiles: cut a big frame into pieces the size of the network input, and put the detections back together.

A 1600 px frame squeezed to a 640 px input keeps 40% of every length: a cow that was 28 px across becomes 11.
Cut the frame into 640 px tiles instead and the cow keeps its 28 px, at the price of six runs per frame.

Run it to see the numbers on the real boxes:
  uv run python p4-detector/tiles.py
"""
import random
import shutil
import statistics as st
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
COWS = ROOT / "data" / "cows"
THERMAL = ROOT / "data" / "thermal-cars"
TILE = 640
OVERLAP = 80  # pixels shared by neighbouring tiles: about two cows, so every cow is whole in at least one tile


def origins(side, tile=TILE, overlap=OVERLAP):
    """Where the tiles start along one side: evenly spaced, the first at 0, the last flush with the far edge."""
    if side <= tile:
        return [0]
    n = -(-(side - tile) // (tile - overlap)) + 1  # ceil
    return [round(i * (side - tile) / (n - 1)) for i in range(n)]


def grid(width, height, tile=TILE, overlap=OVERLAP):
    """Top-left corners of all tiles of a frame."""
    return [(x, y) for y in origins(height, tile, overlap) for x in origins(width, tile, overlap)]


def read_boxes(path, width, height):
    """A YOLO label file -> [n, 5] class, x1, y1, x2, y2 in pixels."""
    rows = [line.split() for line in Path(path).read_text().splitlines() if line.strip()]
    out = np.zeros((len(rows), 5))
    for i, (c, cx, cy, w, h) in enumerate(rows):
        cx, cy, w, h = float(cx) * width, float(cy) * height, float(w) * width, float(h) * height
        out[i] = int(c), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    return out


def boxes_in_tile(boxes, x, y, tile=TILE, keep=0.5):
    """Boxes of the frame -> boxes of one tile, in tile pixels.

    A box cut by the edge of the tile stays only when at least `keep` of its area is inside."""
    if not len(boxes):
        return boxes.copy()
    cut = boxes.copy()
    cut[:, [1, 3]] = (boxes[:, [1, 3]] - x).clip(0, tile)
    cut[:, [2, 4]] = (boxes[:, [2, 4]] - y).clip(0, tile)
    area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 4] - boxes[:, 2])
    inside = (cut[:, 3] - cut[:, 1]) * (cut[:, 4] - cut[:, 2])
    return cut[inside >= keep * area]


def split(mode="order", seed=0):
    """(train names, val names). "order" is the split kept in the repository: the last frames of the flight are
    held out. "random" deals the same frames out at random, and neighbouring frames land on both sides."""
    train = (COWS / "train.txt").read_text().split()
    val = (COWS / "val.txt").read_text().split()
    if mode == "random":
        names = sorted(train + val)
        random.Random(seed).shuffle(names)
        train, val = sorted(names[:len(train)]), sorted(names[len(train):])
    return train, val


def build_dataset(out, mode="order", tiles=True, seed=0):
    """Write a dataset in the layout the training library reads; returns the path of its data.yaml."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    for part, names in zip(("train", "val"), split(mode, seed)):
        (out / "images" / part).mkdir(parents=True)
        (out / "labels" / part).mkdir(parents=True)
        for name in names:
            if not tiles:
                shutil.copyfile(COWS / "images" / f"{name}.jpg", out / "images" / part / f"{name}.jpg")
                shutil.copyfile(COWS / "labels" / f"{name}.txt", out / "labels" / part / f"{name}.txt")
                continue
            image = cv2.imread(str(COWS / "images" / f"{name}.jpg"))
            h, w = image.shape[:2]
            boxes = read_boxes(COWS / "labels" / f"{name}.txt", w, h)
            for x, y in grid(w, h):
                stem = f"{name}_{x}_{y}"
                cv2.imwrite(str(out / "images" / part / f"{stem}.jpg"), image[y:y + TILE, x:x + TILE], [cv2.IMWRITE_JPEG_QUALITY, 92])
                lines = [f"{int(c)} {(x1 + x2) / 2 / TILE:.6f} {(y1 + y2) / 2 / TILE:.6f} {(x2 - x1) / TILE:.6f} {(y2 - y1) / TILE:.6f}"
                         for c, x1, y1, x2, y2 in boxes_in_tile(boxes, x, y)]
                (out / "labels" / part / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    yaml = out / "data.yaml"
    yaml.write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: cow\n")
    return yaml


def build_thermal_dataset(out):
    """The thermal frames as a dataset: they already fit the network input, so no tiles.
    Every fifth frame is held out. Returns the path of data.yaml."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    names = sorted(p.stem for p in (THERMAL / "images").glob("*.jpg"))
    for part, chosen in (("train", [n for i, n in enumerate(names) if i % 5 != 4]), ("val", names[4::5])):
        (out / "images" / part).mkdir(parents=True)
        (out / "labels" / part).mkdir(parents=True)
        for name in chosen:
            shutil.copyfile(THERMAL / "images" / f"{name}.jpg", out / "images" / part / f"{name}.jpg")
            shutil.copyfile(THERMAL / "labels" / f"{name}.txt", out / "labels" / part / f"{name}.txt")
    yaml = out / "data.yaml"
    yaml.write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                    "names:\n  0: person\n  1: car\n  2: bicycle\n  3: other vehicle\n")
    return yaml


def detect_tiled(model, image, conf=0.25, tile=TILE, overlap=OVERLAP, iou=0.5):
    """Run the detector tile by tile and return boxes [n, 4] and scores [n] in frame pixels, best first.

    A box that touches an inner edge of its tile is a cow cut in half: the neighbouring tile sees it whole,
    so the half is dropped. What is still found twice in the overlap is merged by NMS."""
    h, w = image.shape[:2]
    boxes, scores = [], []
    for x, y in grid(w, h, tile, overlap):
        res = model(image[y:y + tile, x:x + tile])
        for (x1, y1, x2, y2), score in zip(res.boxes, res.scores):
            if score < conf:
                continue
            cut = (x1 < 2 and x > 0) or (y1 < 2 and y > 0) or (x2 > tile - 2 and x + tile < w) or (y2 > tile - 2 and y + tile < h)
            if not cut:
                boxes.append([x1 + x, y1 + y, x2 + x, y2 + y])
                scores.append(float(score))
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0)
    boxes, scores = np.array(boxes), np.array(scores)
    xywh = np.column_stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]])
    keep = np.asarray(cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), conf, iou), int).reshape(-1)
    keep = keep[scores[keep].argsort()[::-1]]
    return boxes[keep], scores[keep]


def narrow_sides(target=TILE):
    """Narrow side of every cow in pixels: on the whole frame squeezed to the network input, and on tiles."""
    whole, tiled = [], []
    for label in sorted((COWS / "labels").glob("*.txt")):
        with Image.open(COWS / "images" / f"{label.stem}.jpg") as image:
            w, h = image.size
        for _, x1, y1, x2, y2 in read_boxes(label, w, h):
            side = min(x2 - x1, y2 - y1)
            tiled.append(side)
            whole.append(side * target / max(w, h))
    return whole, tiled


if __name__ == "__main__":
    whole, tiled = narrow_sides()
    frame = cv2.imread(str(next((COWS / "images").glob("*.jpg"))))
    h, w = frame.shape[:2]
    print(f"{len(tiled)} cows on {len(list((COWS / 'images').glob('*.jpg')))} frames of {w}x{h}")
    print(f"whole frame squeezed to {TILE} px: the narrow side of a cow is {st.median(whole):.0f} px (median)")
    print(f"tiles of {TILE} px:               the narrow side of a cow is {st.median(tiled):.0f} px (median)")
    print(f"tiles per frame: {len(grid(w, h))}, starting at x {origins(w)} and y {origins(h)}")
