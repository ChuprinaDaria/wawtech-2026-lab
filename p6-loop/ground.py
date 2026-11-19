"""The ground station: it listens to what comes down the link and prints the drone and its detections
side by side, twice a second.

  uv run python p6-loop/ground.py
"""
import os

os.environ.setdefault("MAVLINK20", "1")  # speak MAVLink 2, as current autopilots do

import argparse
import math
import time

from pymavlink import mavutil


class Picture:
    """What the ground knows right now."""

    def __init__(self):
        self.lat = self.lon = self.height = self.heading = None
        self.angle_x = self.angle_y = None
        self.position_seen = self.target_seen = None
        self.detections = 0

    def update(self, msg, now):
        kind = msg.get_type()
        if kind == "GLOBAL_POSITION_INT":
            self.lat, self.lon, self.height = msg.lat / 1e7, msg.lon / 1e7, msg.relative_alt / 1000
            self.heading = None if msg.hdg == 65535 else msg.hdg / 100
            self.position_seen = now
        elif kind == "LANDING_TARGET":
            self.angle_x, self.angle_y = msg.angle_x, msg.angle_y
            self.target_seen = now
            self.detections += 1


def line(picture, now):
    if picture.position_seen is None:
        return "waiting for the drone"
    heading = "---" if picture.heading is None else f"{picture.heading:03.0f}"
    drone = f"drone {picture.lat:.5f} {picture.lon:.5f}  height {picture.height:.0f} m  heading {heading}"
    if now - picture.position_seen > 1:
        drone += f"  (last heard {now - picture.position_seen:.1f} s ago)"
    if picture.target_seen is None:
        return drone + "  |  no target yet"
    ax, ay = math.degrees(picture.angle_x), math.degrees(picture.angle_y)
    target = f"target {abs(ax):.1f} deg {'right' if ax >= 0 else 'left'}, {abs(ay):.1f} deg {'down' if ay >= 0 else 'up'}"
    return f"{drone}  |  {target}, {now - picture.target_seen:.1f} s ago  |  {picture.detections} detections"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--listen", default="udpin:127.0.0.1:14551", help="where the messages arrive")
    p.add_argument("--seconds", type=float, default=None, help="stop after this long")
    a = p.parse_args(argv)

    link = mavutil.mavlink_connection(a.listen)
    picture, start, last_line = Picture(), time.time(), 0.0
    print(f"listening on {a.listen}. Ctrl-C stops.")
    try:
        while a.seconds is None or time.time() - start < a.seconds:
            msg = link.recv_match(blocking=True, timeout=0.2)
            now = time.time()
            if msg is not None:
                picture.update(msg, now)
            if now - last_line >= 0.5:
                print(line(picture, now))
                last_line = now
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
