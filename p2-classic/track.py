"""Classic vision: follow a bright object. No neural network, no training, three steps per frame:
pick the pixels of one colour, wipe away the specks, take the centre of what is left.

  uv run python p2-classic/track.py               the clip that ships with the lab
  uv run python p2-classic/track.py --source 0    your webcam: hold up something orange

For a file it prints "frame x y" for every frame and saves the path as a picture in runs/track.png.
For a webcam it opens a window; Esc closes it.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# Orange in HSV: hue (0..179 in OpenCV), saturation, value. Hue alone names the colour, whatever the light.
LOW, HIGH = (5, 120, 150), (30, 255, 255)
MIN_AREA = 30  # fewer pixels than this is a speck, not the object
KERNEL = np.ones((3, 3), np.uint8)


def find(frame, low=LOW, high=HIGH):
    """The centre of the coloured object as (x, y), or None when it is not in the frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, low, high)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)  # single stray pixels go away
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] < MIN_AREA:
        return None
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def draw(frame, trail):
    """The frame with the path so far and a ring around the last position."""
    points = [(round(x), round(y)) for x, y in trail]
    for a, b in zip(points, points[1:]):
        cv2.line(frame, a, b, (185, 254, 2), 2, cv2.LINE_AA)
    if points:
        cv2.circle(frame, points[-1], 18, (170, 0, 255), 2, cv2.LINE_AA)
    return frame


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default=str(ROOT / "data" / "ball.mp4"), help="a video file, or a camera index")
    p.add_argument("--low", type=int, nargs=3, default=LOW, metavar=("H", "S", "V"))
    p.add_argument("--high", type=int, nargs=3, default=HIGH, metavar=("H", "S", "V"))
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "track.png")
    a = p.parse_args(argv)

    live = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source) if live else a.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")
    trail, spent, n, last = [], 0.0, 0, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.perf_counter()
        centre = find(frame, tuple(a.low), tuple(a.high))
        spent += time.perf_counter() - t
        if centre:
            trail.append(centre)
        if live:
            cv2.imshow("track", draw(frame, trail[-60:]))
            if cv2.waitKey(1) & 0xFF == 27:
                break
        else:
            print(n, f"{centre[0]:.1f} {centre[1]:.1f}" if centre else "- -")
        n, last = n + 1, frame
    cap.release()
    if live:
        cv2.destroyAllWindows()
    elif last is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.out), draw(last, trail))
    # Timing goes to the other stream, so that the coordinates can be compared line by line.
    print(f"{n} frames, found in {len(trail)}, {1000 * spent / max(n, 1):.2f} ms per frame", file=sys.stderr)


if __name__ == "__main__":
    main()
