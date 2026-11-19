"""Project 4: the ready cow detector does its job on frames it never saw, and its mistakes can be read."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "demo"))

import tiles
import worst
from yolo_onnx import Yolo

MODEL = ROOT / "models" / "cows-n.onnx"


@pytest.fixture(scope="module")
def result():
    return worst.evaluate(Yolo(MODEL), tiles.split()[1][:2])


def test_the_model_knows_one_class():
    assert Yolo(MODEL).names == {0: "cow"}


def test_it_finds_cows_on_held_out_frames(result):
    assert result["tp"] + result["fn"] == 56  # the cows labelled on the first two held-out frames
    assert result["recall"] > 0.85 and result["precision"] > 0.75 and result["ap"] > 0.85


def test_counts_add_up(result):
    for frame in result["frames"]:
        assert frame["hit"].sum() == frame["found"].sum()  # every true detection found exactly one cow
        assert len(frame["found"]) == len(frame["truth"])


def test_whole_frame_misses_what_tiles_find(result):
    """The model was trained on tiles, where a cow is 28 px. On a frame squeezed to 640 px it is 11 px.
    On all sixteen held-out frames recall falls from 0.96 to 0.71; on these two the gap is smaller."""
    squeezed = worst.evaluate(Yolo(MODEL), tiles.split()[1][:2], tiled=False)
    assert squeezed["recall"] < result["recall"] - 0.1


def test_the_page_of_mistakes(result, tmp_path, capsys):
    picked = worst.worst_tiles(result["frames"], n=5)
    assert [t[0] for t in picked] == sorted((t[0] for t in picked), reverse=True)
    page = worst.page(result)
    assert page.shape[1] == 2000 and page.shape[0] > 400
    worst.main(["--out", str(tmp_path / "worst.png"), "--conf", "0.3"])
    assert (tmp_path / "worst.png").stat().st_size > 100_000
    assert "false alarms" in capsys.readouterr().out
