"""The ready weights: present, small enough for git, and the two YOLO files open in ONNX Runtime."""
from pathlib import Path

import onnxruntime as ort

MODELS = Path(__file__).resolve().parent.parent / "models"
FILES = {"yolo26n.onnx": 11, "yolo26n-pose.onnx": 13, "gesture_recognizer.task": 9, "cows-n.onnx": 11}  # name: size limit in MB


def test_files_are_present_and_small():
    for name, limit in FILES.items():
        size = (MODELS / name).stat().st_size / 1e6
        assert 1 < size < limit, (name, size)


def test_nothing_else_is_shipped():
    extra = {f.name for f in MODELS.iterdir()} - set(FILES) - {"CREDITS.md"}
    assert not extra, extra


def test_the_model_trained_here_carries_no_path_from_the_machine_that_trained_it():
    raw = (MODELS / "cows-n.onnx").read_bytes()
    assert b"/home/" not in raw and b"/Users/" not in raw
    session = ort.InferenceSession(str(MODELS / "cows-n.onnx"), providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    assert meta["names"] == "{0: 'cow'}"
    assert meta["description"] == "YOLO26n detector trained on the cows of the lab by p4-detector/train.py"


def test_yolo_files_open():
    for name in ("yolo26n.onnx", "yolo26n-pose.onnx"):
        session = ort.InferenceSession(str(MODELS / name), providers=["CPUExecutionProvider"])
        assert session.get_inputs()[0].shape[1] == 3  # an RGB image goes in
