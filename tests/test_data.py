"""The data that ships with the lab: complete, small enough, and signed."""
import csv
from collections import Counter
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
COWS, THERMAL = ROOT / "data" / "cows", ROOT / "data" / "thermal-cars"


def megabytes(folder):
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6


def test_cows():
    images = sorted((COWS / "images").glob("*.jpg"))
    assert len(images) == 78
    assert {Image.open(p).size for p in images} == {(1600, 1200)}
    boxes = 0
    for p in images:
        rows = [line.split() for line in (COWS / "labels" / f"{p.stem}.txt").read_text().splitlines() if line.strip()]
        assert all(len(r) == 5 and r[0] == "0" and all(0 <= float(v) <= 1 for v in r[1:]) for r in rows)
        boxes += len(rows)
    assert boxes == 2330
    assert megabytes(COWS) < 50


def test_cows_split_is_fixed_and_complete():
    train, val = (COWS / "train.txt").read_text().split(), (COWS / "val.txt").read_text().split()
    assert (len(train), len(val)) == (62, 16)
    assert sorted(train + val) == sorted(p.stem for p in (COWS / "images").glob("*.jpg"))
    assert max(train) < min(val)  # the held-out frames are the last ones of the flight


def test_thermal_slice_is_even():
    images = sorted((THERMAL / "images").glob("*.jpg"))
    assert len(images) == 280
    assert {Image.open(p).size for p in images} == {(640, 512)}
    cells = Counter(tuple(p.stem.split("_")[1:3]) for p in images)
    assert len(cells) == 56 and set(cells.values()) == {5}  # 8 heights x 7 angles, five frames each
    dates = {row["frame"]: row["date"] for row in csv.DictReader(open(THERMAL / "frames.csv"))}
    assert set(dates) == {p.stem for p in images}
    for p in images:
        plain = [line.split() for line in (THERMAL / "labels" / f"{p.stem}.txt").read_text().splitlines()]
        assert all(len(r) == 5 and r[0] in "0123" and all(0 <= float(v) <= 1 for v in r[1:]) for r in plain)
        oriented = [line.split() for line in (THERMAL / "oriented" / f"{p.stem}.txt").read_text().splitlines()]
        assert all(len(r) == 6 and r[0] in "0123" for r in oriented)
    assert megabytes(THERMAL) < 25


def test_sources_are_signed():
    credits = (ROOT / "data" / "CREDITS.md").read_text()
    for word in ("universe.roboflow.com/nsg/dec-15", "CC BY 4.0", "HIT-UAV", "zenodo.org/records/7633134", "Suo"):
        assert word in credits, word
    assert "CC BY 4.0" in (COWS / "README.dataset.txt").read_text()
