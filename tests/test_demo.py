"""The stage demo, checked without a camera and without a window."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import draw
from demo import Demo
from hands import L_SHOULDER, L_WRIST, NOSE, R_SHOULDER, R_WRIST, hand_raised
from yolo_onnx import Yolo

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


def person(left_wrist_y, right_wrist_y, wrist_conf=0.9):
    """Nose at y=50, shoulders at y=100; smaller y is higher in the image."""
    k = np.zeros((17, 3))
    k[:, 2] = 0.9
    k[NOSE, :2] = (100, 50)
    k[L_SHOULDER, :2], k[R_SHOULDER, :2] = (80, 100), (120, 100)
    k[L_WRIST, :2], k[R_WRIST, :2] = (70, left_wrist_y), (130, right_wrist_y)
    k[[L_WRIST, R_WRIST], 2] = wrist_conf
    return k


def test_hands_down():
    assert not hand_raised(person(180, 180))


def test_one_hand_above_shoulder():
    assert hand_raised(person(180, 80))
    assert hand_raised(person(80, 180))


def test_nose_level_is_stricter():
    chin_on_hand = person(180, 80)  # wrist between shoulder and nose
    assert not hand_raised(chin_on_hand, level="nose")
    assert hand_raised(person(180, 20), level="nose")


def test_unsure_wrist_does_not_count():
    assert not hand_raised(person(20, 20, wrist_conf=0.2))


def test_letterbox_keeps_proportions():
    model = Yolo(MODELS / "yolo26n.onnx", imgsz=640)
    canvas, r, left, top = model._letterbox(np.zeros((720, 1280, 3), np.uint8))
    assert canvas.shape == (384, 640, 3)  # 1280x720 -> 640x360, padded to a multiple of 32
    assert (r, left, top) == (0.5, 0, 12)


def test_empty_frame_gives_no_boxes():
    for name in ("yolo26n.onnx", "yolo26n-pose.onnx"):
        res = Yolo(MODELS / name)(np.full((480, 640, 3), 114, np.uint8))
        assert len(res.boxes) == len(res.scores) == len(res.classes)
        assert (res.scores < 0.5).all()
        assert res.candidates == 300


def test_drawing_survives_points_outside_the_frame():
    img = np.zeros((200, 300, 3), np.uint8)
    pts = np.random.default_rng(0).uniform(-80, 380, (21, 2)).astype(np.float32)
    draw.hand(img, pts)
    draw.ghost(img, pts, draw.hand)
    draw.body(img, np.c_[pts[:17], np.ones(17)])
    draw.badge(img, "label", -50, -50, draw.OK, 0.6)
    draw.box(img, (-20, -20, 500, 500), draw.OK, 2)
    assert img.any()


def test_every_mode_and_key_runs():
    demo = Demo(SimpleNamespace(
        pose=MODELS / "yolo26n-pose.onnx", detector=MODELS / "yolo26n.onnx",
        gestures=MODELS / "gesture_recognizer.task",
        imgsz=640, level="shoulder", conf=0.5, mirror=False))
    frame = np.full((720, 1280, 3), 114, np.uint8)
    for k in "123" + "-=67890 ":  # "6" was the women / men counter: it must now do nothing
        demo.key(ord(k))
        for mode in (1, 2, 3):
            demo.mode = mode
            assert demo.step(frame.copy()).shape == frame.shape
    assert demo.pose.imgsz == 960 and demo.mirror


def test_no_face_classifier_is_shipped():
    assert not (ROOT / "demo" / "gender.py").exists()
    assert not [f.name for f in MODELS.iterdir() if "fairface" in f.name or "gender" in f.name]
    source = (ROOT / "demo" / "demo.py").read_text(encoding="utf-8").lower()
    assert "gender" not in source and "women" not in source
