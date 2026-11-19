"""The libraries the lab stands on: they import, and they are the versions the stage demo was tested with."""
import importlib.metadata as md

PINS = {"mediapipe": "1.2.3", "numpy": "2.5.5", "onnxruntime": "1.32.0", "opencv-contrib-python": "5.0.0.93"}


def test_pinned_versions():
    assert {name: md.version(name) for name in PINS} == PINS


def test_everything_imports():
    import cv2, mediapipe, numpy, onnxruntime, PIL  # noqa: F401
    from pymavlink import mavutil  # noqa: F401
