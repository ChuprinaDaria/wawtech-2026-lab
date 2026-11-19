"""Project 3: the formula gives the numbers printed in the roadmap, and the map of the frame behaves."""
import math

import pytest

import bricks
from pixels import focal_px, focal_px_from_lens, main, pixels, ray, zone

F = focal_px(1280, 60)  # the example camera of the roadmap


def test_numbers_printed_in_the_roadmap():
    assert round(pixels(1.8, 100, 60, F)) == 10
    assert round(pixels(4.5, 100, 60, F)) == 25
    assert round(pixels(1.8, 100, 30, F)) == 17


def test_slant_range_and_reach():
    assert ray(0, 0, 100, 60, F)[1] == pytest.approx(200)
    assert [round(F * 1.8 / n) for n in (8, 16, 32)] == [249, 125, 62]


def test_focal_length_from_a_specification_sheet():
    assert focal_px_from_lens(25, 17) == pytest.approx(1470.6, abs=0.1)
    assert focal_px(640, 2 * math.degrees(math.atan(320 / 1470.6))) == pytest.approx(1470.6, abs=0.1)


def test_a_ray_above_the_horizon_hits_nothing():
    assert ray(0, -600, 100, 80, F) is None
    assert pixels(1.8, 100, 80, F, v=-600) is None


def test_the_bottom_of_the_frame_is_closer():
    top, middle, bottom = (pixels(1.8, 50, 70, F, v=v) for v in (-300, 0, 300))
    assert top < middle < bottom


def test_zones_follow_the_table_of_chapter_5():
    assert [zone(px)[0] for px in (3, 6, 12, 20, 40)] == ["noise", "a dot", "a small object", "an object", "detail"]


def test_calculator_prints_the_roadmap_example(capsys):
    main(["--height", "100", "--ona", "60"])
    out = capsys.readouterr().out
    assert "slant range 200 m" in out and "10.0 px" in out and "24.9 px" in out


def test_brick_map():
    grid = bricks.brick_map(1280, 720, F, 50, 70, cols=8, rows=5)
    assert len(grid) == 5 and all(len(line) == 8 for line in grid)
    assert grid[0][3] < grid[2][3] < grid[4][3]          # further up the frame, fewer pixels
    assert grid[2][0] == pytest.approx(grid[2][7])       # no roll: left and right are the same
    rolled = bricks.brick_map(1280, 720, F, 50, 70, roll=15, cols=8, rows=5)
    assert rolled[2][0] != pytest.approx(rolled[2][7])
    assert None in bricks.brick_map(1280, 720, F, 50, 85, cols=8, rows=5)[0]  # the top row looks at the sky


def test_bricks_saves_a_picture_without_a_window(tmp_path, capsys):
    out = tmp_path / "bricks.png"
    bricks.main(["--out", str(out)])
    assert out.stat().st_size > 1000
    assert bricks.draw(bricks.brick_map(1280, 720, F, 50, 70), 1280, 720).shape == (720, 1280, 3)
    assert "saved" in capsys.readouterr().out
