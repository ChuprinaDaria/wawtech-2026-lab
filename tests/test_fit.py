"""Project 5: the 8-bit copy is smaller and still finds the cows; quantising the head as well loses them."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demo"))

import fit
from yolo_onnx import Yolo

MODEL = ROOT / "models" / "cows-n.onnx"


@pytest.fixture(scope="module")
def blobs():
    return fit.calibration("photos", 8, 640)


def test_calibration_pictures(blobs):
    assert len(blobs) == 8 and blobs[0].shape == (1, 3, 640, 640)
    assert 0 <= blobs[0].min() and blobs[0].max() <= 1
    noise = fit.calibration("noise", 3, 480)
    assert len(noise) == 3 and noise[0].shape == (1, 3, 480, 480)
    assert fit.calibration("black", 2, 320)[1].max() == 0


def test_the_head_is_the_last_block():
    head = fit.head_nodes(MODEL)
    assert len(head) > 50 and len({name.split("/")[1] for name in head}) == 1


def test_eight_bits_with_the_head_in_float(blobs, tmp_path):
    small = fit.quantise(MODEL, tmp_path / "small.onnx", blobs)
    assert small.stat().st_size < 0.45 * MODEL.stat().st_size
    assert Yolo(small).names == {0: "cow"}  # the class names survive
    before, after = fit.measure(MODEL, frames=1), fit.measure(small, frames=1)
    assert before["f1"] > 0.8 and after["f1"] > before["f1"] - 0.08


def test_eight_bits_everywhere_loses_the_boxes(blobs, tmp_path):
    broken = fit.quantise(MODEL, tmp_path / "all.onnx", blobs, whole=True)
    assert fit.measure(broken, frames=1)["f1"] < 0.2


def test_the_table(tmp_path, capsys):
    fit.main(["--frames", "1", "--calib-count", "4", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert "megabytes" in out and "8 bit, head in float" in out
    assert (tmp_path / "cows-n-int8.onnx").exists()
