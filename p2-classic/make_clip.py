"""Make the practice clip: a bright ball moving over a noisy background, along a path that is known exactly.

  uv run python p2-classic/make_clip.py                          rewrites data/ball.mp4
  uv run python p2-classic/make_clip.py --colour 60 220 60 --out runs/green.mp4
"""
import argparse
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WIDTH, HEIGHT, FRAMES, FPS, RADIUS = 640, 360, 90, 30, 14
ORANGE = (40, 200, 255)  # blue, green, red: the order OpenCV keeps colours in


def path(i):
    """The true centre of the ball in frame i."""
    return 60 + 5.5 * i, 180 + 110 * math.sin(i / 9)


def frame(i, colour=ORANGE, rng=None):
    rng = rng or np.random.default_rng(i)
    image = cv2.GaussianBlur(rng.integers(20, 90, (HEIGHT, WIDTH, 3), dtype=np.uint8), (0, 0), 2)
    x, y = path(i)
    cv2.circle(image, (round(x), round(y)), RADIUS, colour, -1, cv2.LINE_AA)
    return image


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "data" / "ball.mp4")
    p.add_argument("--colour", type=int, nargs=3, default=ORANGE, metavar=("B", "G", "R"))
    a = p.parse_args(argv)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    rng = np.random.default_rng(0)
    for i in range(FRAMES):
        writer.write(frame(i, tuple(a.colour), rng))
    writer.release()
    print(f"{FRAMES} frames of {WIDTH}x{HEIGHT} written to {a.out}")


if __name__ == "__main__":
    main()
