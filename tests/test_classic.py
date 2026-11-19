"""Project 2: the practice clip ships with the lab, and the tracker follows the ball along its known path."""
from pathlib import Path

import cv2
import numpy as np
import pytest

import make_clip
import same
import track

ROOT = Path(__file__).resolve().parent.parent
CLIP = ROOT / "data" / "ball.mp4"


def frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
    cap.release()


def test_the_clip_ships_and_is_small():
    assert 100_000 < CLIP.stat().st_size < 1_000_000
    clip = list(frames(CLIP))
    assert len(clip) == make_clip.FRAMES and clip[0].shape == (make_clip.HEIGHT, make_clip.WIDTH, 3)


def test_the_tracker_follows_the_known_path():
    for i, frame in enumerate(frames(CLIP)):
        x, y = track.find(frame)
        true_x, true_y = make_clip.path(i)
        assert abs(x - true_x) < 1 and abs(y - true_y) < 1, i


def test_nothing_to_find():
    assert track.find(np.zeros((360, 640, 3), np.uint8)) is None
    speck = np.zeros((360, 640, 3), np.uint8)
    speck[100:103, 100:103] = make_clip.ORANGE  # nine pixels: a speck, not the object
    assert track.find(speck) is None
    assert track.find(make_clip.frame(0, colour=(60, 220, 60))) is None  # a green ball is not orange


def test_another_colour_needs_another_range():
    green = make_clip.frame(10, colour=(60, 220, 60))
    x, y = track.find(green, (45, 120, 120), (75, 255, 255))
    assert abs(x - make_clip.path(10)[0]) < 1 and abs(y - make_clip.path(10)[1]) < 1


def test_make_clip_writes_a_readable_file(tmp_path, capsys):
    make_clip.main(["--out", str(tmp_path / "clip.mp4")])
    assert len(list(frames(tmp_path / "clip.mp4"))) == make_clip.FRAMES
    assert "written" in capsys.readouterr().out


def test_the_tracker_prints_one_line_per_frame(tmp_path, capsys):
    track.main(["--out", str(tmp_path / "track.png")])
    out, err = capsys.readouterr()
    lines = out.splitlines()
    assert len(lines) == make_clip.FRAMES
    n, x, y = lines[0].split()
    assert n == "0" and abs(float(x) - 60) < 1 and abs(float(y) - 180) < 1
    assert "ms per frame" in err and (tmp_path / "track.png").stat().st_size > 10_000


def test_comparing_two_runs(tmp_path, capsys):
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("0 60.0 180.0\n1 65.5 192.2\n2 - -\n")
    b.write_text("0 60.2 180.1\n1 65.4 192.0\n2 - -\n")
    assert same.largest_difference(same.read(a), same.read(b)) == pytest.approx(0.2)
    same.main([str(a), str(b)])
    assert "agree" in capsys.readouterr().out
    b.write_text("0 60.2 180.1\n1 69.4 192.0\n2 - -\n")
    with pytest.raises(SystemExit):
        same.main([str(a), str(b)])
    b.write_text("0 60.2 180.1\n1 - -\n2 - -\n")
    assert same.largest_difference(same.read(a), same.read(b)) == float("inf")
