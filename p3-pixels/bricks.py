"""The map of the frame: cut it into bricks, count the pixels on the target in the centre of each, colour it.

The top of the frame looks far and the bottom looks near, so one number for the whole frame lies.

Run it:
  uv run python p3-pixels/bricks.py --height 50 --ona 70 --roll 15
It prints the map and saves it as a picture in runs/bricks.png.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from pixels import focal_px, pixels

ROOT = Path(__file__).resolve().parent.parent
DOT, SMALL = 8, 16  # px on the narrow side: below DOT a dot, from SMALL an object
PINK, VIOLET, MINT, SKY, INK = (170, 0, 255), (255, 150, 157), (185, 254, 2), (44, 10, 23), (44, 10, 23)  # BGR


def brick_map(width, height_px, f, height, ona, roll=0.0, cols=8, rows=5, size=1.8):
    """rows x cols of pixels on a target of the given size; None where the brick looks above the horizon."""
    cw, ch = width / cols, height_px / rows
    return [
        [pixels(size, height, ona, f, (c + 0.5) * cw - width / 2, (r + 0.5) * ch - height_px / 2, roll) for c in range(cols)]
        for r in range(rows)
    ]


def colour(px):
    return SKY if px is None else PINK if px < DOT else VIOLET if px < SMALL else MINT


def draw(grid, width, height_px):
    """The map as a picture, the size of the frame itself."""
    rows, cols = len(grid), len(grid[0])
    cw, ch = width / cols, height_px / rows
    img = np.zeros((height_px, width, 3), np.uint8)
    for r, line in enumerate(grid):
        for c, px in enumerate(line):
            x1, y1, x2, y2 = round(c * cw), round(r * ch), round((c + 1) * cw), round((r + 1) * ch)
            cv2.rectangle(img, (x1, y1), (x2, y2), colour(px), -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), INK, 2)
            if px is not None:
                text = f"{px:.0f}" if px >= 9.95 else f"{px:.1f}"
                scale = min(cw, ch) / 110
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
                cv2.putText(img, text, (round((x1 + x2 - tw) / 2), round((y1 + y2 + th) / 2)),
                            cv2.FONT_HERSHEY_SIMPLEX, scale, INK, 2, cv2.LINE_AA)
    return img


def as_text(grid):
    return "\n".join(" ".join("    ." if px is None else f"{px:5.1f}" for px in line) for line in grid)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--height", type=float, default=50, help="metres above the ground")
    p.add_argument("--ona", type=float, default=70, help="camera axis, degrees from straight down")
    p.add_argument("--roll", type=float, default=0, help="roll of the camera, degrees")
    p.add_argument("--hfov", type=float, default=60, help="horizontal field of view, degrees")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--frame-height", type=int, default=720)
    p.add_argument("--size", type=float, default=1.8, help="the narrow side of the target, metres")
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "bricks.png")
    a = p.parse_args(argv)

    grid = brick_map(a.width, a.frame_height, focal_px(a.width, a.hfov), a.height, a.ona, a.roll, a.cols, a.rows, a.size)
    print(f"pixels on a {a.size} m target, brick by brick (a dot means sky):")
    print(as_text(grid))
    print(f"pink under {DOT} px: a dot. violet under {SMALL} px: a small object. mint: an object.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), draw(grid, a.width, a.frame_height))
    print("saved", a.out)


if __name__ == "__main__":
    main()
