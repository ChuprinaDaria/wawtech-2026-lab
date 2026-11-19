"""Project 4 without the training library: tiles, putting detections back together, counting hits."""
import statistics as st
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import tiles
from score import average_precision, iou, match, prf


def test_origins_cover_the_side_and_end_flush():
    assert tiles.origins(1600) == [0, 480, 960]
    assert tiles.origins(1200) == [0, 560]
    assert tiles.origins(640) == [0] and tiles.origins(500) == [0]
    for side in (641, 700, 1280, 1920, 4000):
        xs = tiles.origins(side)
        assert xs[0] == 0 and xs[-1] == side - 640
        assert all(0 < b - a <= 640 - 80 for a, b in zip(xs, xs[1:]))  # neighbours share at least the overlap


def test_six_tiles_per_frame():
    assert len(tiles.grid(1600, 1200)) == 6


def test_boxes_follow_their_tile():
    boxes = np.array([[0, 100, 100, 140, 130],    # inside the first tile
                      [0, 620, 300, 660, 330],    # half of it is inside: stays, cut at the edge
                      [0, 630, 400, 690, 430],    # a sixth is inside: dropped
                      [0, 900, 900, 940, 930]], float)
    cut = tiles.boxes_in_tile(boxes, 0, 0)
    assert cut.tolist() == [[0, 100, 100, 140, 130], [0, 620, 300, 640, 330]]
    assert tiles.boxes_in_tile(boxes, 480, 0).tolist() == [[0, 140, 300, 180, 330], [0, 150, 400, 210, 430]]
    assert len(tiles.boxes_in_tile(np.zeros((0, 5)), 0, 0)) == 0


def test_read_boxes(tmp_path):
    (tmp_path / "a.txt").write_text("0 0.5 0.5 0.1 0.2\n\n")
    assert tiles.read_boxes(tmp_path / "a.txt", 1600, 1200).tolist() == [[0, 720, 480, 880, 720]]
    (tmp_path / "empty.txt").write_text("")
    assert tiles.read_boxes(tmp_path / "empty.txt", 1600, 1200).shape == (0, 5)


def test_the_numbers_of_the_lesson():
    whole, tiled = tiles.narrow_sides()
    assert len(tiled) == 2330
    assert round(st.median(whole)) == 11 and round(st.median(tiled)) == 28


class Blobs:
    """A stand-in detector: finds white rectangles on black, sure of every one."""
    def __call__(self, tile):
        _, _, stats, _ = cv2.connectedComponentsWithStats((tile[:, :, 0] > 128).astype(np.uint8))
        boxes = np.array([[x, y, x + w, y + h] for x, y, w, h, _ in stats[1:]], float).reshape(-1, 4)
        return SimpleNamespace(boxes=boxes, scores=np.full(len(boxes), 0.9))


def test_detections_come_back_once_each():
    cows = [(0, 300, 30, 340),        # at the edge of the frame
            (470, 100, 510, 130),     # cut by the left edge of the second tile, whole in the first
            (520, 400, 560, 430),     # whole in two tiles at once
            (1500, 1100, 1540, 1140)]
    frame = np.zeros((1200, 1600, 3), np.uint8)
    for x1, y1, x2, y2 in cows:
        frame[y1:y2, x1:x2] = 255
    boxes, scores = tiles.detect_tiled(Blobs(), frame)
    assert sorted(boxes.tolist()) == sorted([list(map(float, c)) for c in cows])
    assert len(scores) == 4
    assert tiles.detect_tiled(Blobs(), np.zeros((1200, 1600, 3), np.uint8))[0].shape == (0, 4)


def test_split_and_dataset(tmp_path):
    train, val = tiles.split()
    assert (len(train), len(val)) == (62, 16) and not set(train) & set(val)
    mixed_train, mixed_val = tiles.split("random")
    assert sorted(mixed_train + mixed_val) == sorted(train + val) and mixed_val != val
    yaml = tiles.build_dataset(tmp_path / "d", tiles=False)
    assert len(list((tmp_path / "d" / "images" / "val").glob("*.jpg"))) == 16
    assert "0: cow" in yaml.read_text()


def test_iou():
    a = [[0, 0, 10, 10]]
    assert iou(a, a)[0, 0] == pytest.approx(1)
    assert iou(a, [[20, 20, 30, 30]])[0, 0] == 0
    assert iou(a, [[5, 0, 15, 10]])[0, 0] == pytest.approx(1 / 3)
    assert iou(np.zeros((0, 4)), a).shape == (0, 1)


def test_one_label_goes_to_one_prediction():
    hit, found = match([[0, 0, 10, 10], [1, 0, 11, 10]], [0.6, 0.9], [[0, 0, 10, 10]])
    assert hit.tolist() == [False, True] and found.tolist() == [True]  # the surer box takes the label
    hit, found = match([[50, 50, 60, 60]], [0.9], [[0, 0, 10, 10]])
    assert hit.tolist() == [False] and found.tolist() == [False]
    assert match(np.zeros((0, 4)), [], [[0, 0, 10, 10]])[1].tolist() == [False]


def test_precision_recall_f1():
    assert prf(8, 2, 2) == pytest.approx((0.8, 0.8, 0.8))
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)


def test_average_precision():
    assert average_precision([0.9, 0.8], [True, True], 2) == pytest.approx(1)
    assert average_precision([0.9, 0.8], [False, False], 2) == 0
    assert average_precision([0.9, 0.8, 0.7], [True, False, True], 2) == pytest.approx(5 / 6)
    assert average_precision([], [], 3) == 0


def test_thermal_dataset(tmp_path):
    yaml = tiles.build_thermal_dataset(tmp_path / "t")
    train, val = (len(list((tmp_path / "t" / "images" / part).glob("*.jpg"))) for part in ("train", "val"))
    assert (train, val) == (224, 56)
    assert "1: car" in yaml.read_text()
