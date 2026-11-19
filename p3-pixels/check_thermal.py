"""Check the formula against real boxes: thermal frames from a drone, with the height and the camera angle
written in every file name.

The name is T_HH_AA_W_NNNNN: T is 0 for day and 1 for night, HH is the height in metres, AA is the angle of
the camera below the horizon in degrees (90 = straight down), W is the weather, NNNNN is a serial number.
So ONA, the angle from straight down, is 90 - AA.

Run it:
  uv run python p3-pixels/check_thermal.py
"""
import argparse
import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

from pixels import focal_px_from_lens, pixels

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "thermal-cars"
WIDTH, HEIGHT = 640, 512
FOCAL = focal_px_from_lens(25, 17)  # the paper: a 25 mm lens; the sensor has a 17 um pixel pitch
CAR_WIDTH = 1.8                     # metres, the same example vehicle as in the roadmap
CAR = 1                             # class index of "Car" in the label files


def parse_name(stem):
    t, height, angle, weather, number = (int(x) for x in stem.split("_"))
    return dict(night=bool(t), height=height, angle=angle, ona=90 - angle, weather=weather, number=number)


def cars(folder=DATA):
    """Every car that is fully inside its frame: where it is, how wide it is, and what the formula predicts."""
    dates = {row["frame"]: row["date"] for row in csv.DictReader(open(folder / "frames.csv"))}
    out = []
    for path in sorted((folder / "oriented").glob("*.txt")):
        frame = parse_name(path.stem)
        plain = [line.split() for line in (folder / "labels" / path.name).read_text().splitlines()]
        plain = sorted(min(float(w) * WIDTH, float(h) * HEIGHT) for c, _, _, w, h in plain if int(c) == CAR)
        for line in path.read_text().splitlines():
            cls, cx, cy, w, h, _ = line.split()
            cx, cy, w, h = float(cx), float(cy), float(w), float(h)
            if int(cls) != CAR or not (20 < cx < WIDTH - 20 and 20 < cy < HEIGHT - 20):
                continue
            predicted = pixels(CAR_WIDTH, frame["height"], frame["ona"], FOCAL, cx - WIDTH / 2, cy - HEIGHT / 2)
            out.append(dict(frame, date=dates[path.stem], short=min(w, h), long=max(w, h), predicted=predicted,
                            plain=st.median(plain) if plain else None))
    return out


def ratios(rows, key):
    """Median of measured / predicted for every group; groups with fewer than 8 cars are left out."""
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return {k: (st.median(r["short"] / r["predicted"] for r in v), len(v), v) for k, v in sorted(groups.items()) if len(v) >= 8}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--focal", type=float, default=FOCAL, help="focal length in pixels, to try your own value")
    p.add_argument("--by", choices=["date", "height"], default="date", help="how to group the frames that look down")
    a = p.parse_args(argv)

    rows = cars()
    if a.focal != FOCAL:
        for r in rows:
            r["predicted"] *= a.focal / FOCAL
    print(f"{len(rows)} cars, focal length {a.focal:.0f} px, car width {CAR_WIDTH} m\n")

    down = [r for r in rows if r["angle"] >= 80]
    print("Camera looking down (angle 80 and 90). Width of the car in pixels: the short side of the oriented box.")
    print(f"{a.by:>10} {'height':>6} {'cars':>5} {'predicted':>9} {'measured':>8} {'ratio':>6} {'plain box':>9}")
    key = (lambda r: (r["date"], r["height"])) if a.by == "date" else (lambda r: ("", r["height"]))
    for (date, height), (ratio, n, group) in ratios(down, key).items():
        plain = st.median(r["plain"] for r in group)
        print(f"{date:>10} {height:>6} {n:>5} {st.median(r['predicted'] for r in group):>9.1f} "
              f"{st.median(r['short'] for r in group):>8.1f} {ratio:>6.2f} {plain:>9.1f}")

    print("\nAll angles, all flights together.")
    print(f"{'angle':>5} {'ONA':>4} {'cars':>5} {'ratio':>6}")
    for angle, (ratio, n, _) in ratios(rows, lambda r: r["angle"]).items():
        print(f"{angle:>5} {90 - angle:>4} {n:>5} {ratio:>6.2f}")
    print("\nratio = measured / predicted. 1.00 means the formula and the picture agree.")


if __name__ == "__main__":
    main()
