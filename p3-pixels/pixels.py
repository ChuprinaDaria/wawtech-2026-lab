"""How many pixels does the target get? The calculator from chapter 5 of the roadmap.

One model: a pinhole camera over flat ground.
  f   = (W / 2) / tan(HFOV / 2)   focal length in pixels, from the frame width and the horizontal field of view
  SR  = H / cos(ONA)              slant range; ONA is the angle of the camera axis from straight down
  px  = f * L / SR                pixels across a target of size L in the middle of the frame

Run it:
  uv run python p3-pixels/pixels.py --height 100 --ona 60
"""
import argparse
import math

# Narrow side in pixels -> what is there and what works. The table from chapter 5.
ZONES = (
    (4, "noise", "motion only: the difference between frames"),
    (8, "a dot", "a network that paints a mask or a heat map, at full resolution"),
    (16, "a small object", "a detector on tiles with a head for small scales"),
    (32, "an object", "an ordinary detector, and a box you can track"),
    (math.inf, "detail", "anything, classic methods included"),
)


def focal_px(width, hfov):
    """Focal length in pixels from the frame width and the horizontal field of view in degrees."""
    return (width / 2) / math.tan(math.radians(hfov / 2))


def focal_px_from_lens(focal_mm, pitch_um):
    """The same number from a specification sheet: lens in millimetres, pixel pitch in micrometres."""
    return focal_mm * 1000 / pitch_um


def ray(u, v, height, ona, f, roll=0.0):
    """A pixel -> (pixels per metre of target, slant range in metres); None when the ray never reaches the ground.

    u, v are counted from the centre of the frame: u to the right, v down."""
    t, r = math.radians(ona), math.radians(roll)
    down = v * math.cos(r) + u * math.sin(r)  # how far down the pixel is once the roll is undone
    k = f * math.cos(t) + down * math.sin(t)  # f times the cosine of this ray's own angle from straight down
    if k <= 0:
        return None
    return k / height, height * math.sqrt(u * u + v * v + f * f) / k


def pixels(size, height, ona, f, u=0.0, v=0.0, roll=0.0):
    """Pixels across a target of the given size in metres, seen at pixel (u, v); None above the horizon."""
    hit = ray(u, v, height, ona, f, roll)
    return None if hit is None else size * hit[0]


def zone(px):
    """(what is there, what works) for this many pixels on the narrow side."""
    for limit, what, method in ZONES:
        if px < limit:
            return what, method


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--height", type=float, default=100, help="metres above the ground")
    p.add_argument("--ona", type=float, default=60, help="camera axis, degrees from straight down (0 = nadir)")
    p.add_argument("--hfov", type=float, default=60, help="horizontal field of view, degrees")
    p.add_argument("--width", type=int, default=1280, help="frame width in pixels, at the detector input")
    p.add_argument("--narrow", type=float, default=1.8, help="the target nose-on, metres")
    p.add_argument("--long", type=float, default=4.5, help="the target side-on, metres")
    a = p.parse_args(argv)

    f = focal_px(a.width, a.hfov)
    hit = ray(0, 0, a.height, a.ona, f)
    if hit is None:
        raise SystemExit("the camera axis does not reach the ground: ONA must be below 90")
    ppm, sr = hit
    print(f"focal length {f:.0f} px, slant range {sr:.0f} m, one pixel covers {100 / ppm:.0f} cm")
    for name, size in (("nose-on", a.narrow), ("side-on", a.long)):
        what, method = zone(size * ppm)
        print(f"{name} {size} m: {size * ppm:5.1f} px  {what}: {method}")
    print("range for 8 / 16 / 32 px on the narrow side:", ", ".join(f"{f * a.narrow / n:.0f} m" for n in (8, 16, 32)))


if __name__ == "__main__":
    main()
