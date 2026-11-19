"""Telemetry over video: what the drone knows, drawn on what the drone sees. Every detection goes on to the
ground station as a message.

Three terminals:
  uv run python p6-loop/ground.py
  uv run python p6-loop/toy_drone.py
  uv run python p6-loop/overlay.py              a window; Esc closes it
  uv run python p6-loop/overlay.py --headless   no window, one line a second: for a board without a screen

The "detector" here is the colour tracker of project 2, so that nothing needs training.
"""
import os

os.environ.setdefault("MAVLINK20", "1")  # speak MAVLink 2, as current autopilots do

import argparse
import math
import sys
import time
from pathlib import Path

import cv2
from pymavlink import mavutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "p2-classic"))

from track import find  # noqa: E402

HFOV = 60.0   # horizontal field of view of the camera, degrees
STALE = 1.0   # telemetry older than this many seconds is not to be trusted
MINT, PINK, INK = (185, 254, 2), (170, 0, 255), (44, 10, 23)  # BGR


class Telemetry:
    """The last thing the drone said about itself, and when it said it."""

    def __init__(self):
        self.lat = self.lon = self.height = self.roll = self.pitch = self.yaw = None
        self.seen = None

    def update(self, msg, now):
        kind = msg.get_type()
        if kind == "GLOBAL_POSITION_INT":
            self.lat, self.lon, self.height = msg.lat / 1e7, msg.lon / 1e7, msg.relative_alt / 1000
        elif kind == "ATTITUDE":
            self.roll, self.pitch, self.yaw = msg.roll, msg.pitch, msg.yaw
        else:
            return
        self.seen = now

    def age(self, now):
        return None if self.seen is None else now - self.seen


def listen(link, telemetry, now):
    """Take everything that has arrived since the last frame."""
    while True:
        msg = link.recv_match(blocking=False)
        if msg is None:
            return
        telemetry.update(msg, now)


def angles(x, y, width, height, hfov=HFOV):
    """A pixel -> how far the object is from the camera axis, in radians: to the right, and down."""
    f = (width / 2) / math.tan(math.radians(hfov / 2))  # focal length in pixels, as in project 3
    return math.atan((x - width / 2) / f), math.atan((y - height / 2) / f)


def report(link, centre, shape):
    """Send one detection as LANDING_TARGET: the message MAVLink has for "a camera sees a target there"."""
    ax, ay = angles(centre[0], centre[1], shape[1], shape[0])
    link.mav.landing_target_send(round(time.time() * 1e6), 0, mavutil.mavlink.MAV_FRAME_BODY_FRD, ax, ay,
                                 0, 0, 0)  # distance and size are not known here: zeros


def relay(link, telemetry, ms):
    """Pass the position on, so that the ground sees the drone and the detection side by side."""
    if telemetry.lat is None:
        return
    heading = 65535 if telemetry.yaw is None else round(math.degrees(telemetry.yaw) % 360 * 100) % 36000
    link.mav.global_position_int_send(ms, round(telemetry.lat * 1e7), round(telemetry.lon * 1e7), 0,
                                      round(telemetry.height * 1000), 0, 0, 0, heading)


def summary(telemetry, now):
    age = telemetry.age(now)
    if age is None:
        return "no telemetry yet", False
    if age > STALE:
        return f"TELEMETRY LOST  {age:.1f} s", False
    heading = "---" if telemetry.yaw is None else f"{math.degrees(telemetry.yaw) % 360:03.0f}"
    height = "--" if telemetry.height is None else f"{telemetry.height:.0f}"
    return f"height {height} m   heading {heading}   telemetry {age:.1f} s old", True


def hud(frame, telemetry, now, centre=None):
    """Draw the horizon, the numbers and the detection on the frame."""
    h, w = frame.shape[:2]
    text, fresh = summary(telemetry, now)
    if telemetry.roll is not None:
        f = (w / 2) / math.tan(math.radians(HFOV / 2))
        cy = h / 2 + f * math.tan(telemetry.pitch)  # nose up: the horizon slides down the picture
        dx, dy = w * math.cos(telemetry.roll), w * math.sin(telemetry.roll)  # banked right: its right end rises
        cv2.line(frame, (round(w / 2 - dx), round(cy + dy)), (round(w / 2 + dx), round(cy - dy)),
                 MINT if fresh else PINK, 2, cv2.LINE_AA)
    cv2.rectangle(frame, (0, 0), (w, 34), INK, -1)
    cv2.putText(frame, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, MINT if fresh else PINK, 2, cv2.LINE_AA)
    if centre:
        ax, ay = angles(centre[0], centre[1], w, h)
        cv2.circle(frame, (round(centre[0]), round(centre[1])), 20, PINK, 2, cv2.LINE_AA)
        cv2.putText(frame, f"{math.degrees(ax):+.1f} {math.degrees(ay):+.1f} deg", (round(centre[0]) + 26, round(centre[1]) + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, PINK, 2, cv2.LINE_AA)
    return frame


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default=str(ROOT / "data" / "ball.mp4"), help="a video file, played in a loop, or a camera index")
    p.add_argument("--listen", default="udpin:127.0.0.1:14550", help="where the telemetry of the drone arrives")
    p.add_argument("--to", default="udpout:127.0.0.1:14551", help="where the ground station listens")
    p.add_argument("--headless", action="store_true", help="no window, one line a second")
    p.add_argument("--seconds", type=float, default=None, help="stop after this long")
    a = p.parse_args(argv)

    live = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source) if live else a.source)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")
    drone = mavutil.mavlink_connection(a.listen)
    ground = mavutil.mavlink_connection(a.to, source_system=1, source_component=191)  # 191: an onboard computer
    telemetry, start, last_line, sent = Telemetry(), time.time(), 0.0, 0
    try:
        while a.seconds is None or time.time() - start < a.seconds:
            ok, frame = cap.read()
            if not ok:
                if live or not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                    break
                continue  # the clip starts again
            now = time.time()
            listen(drone, telemetry, now)
            centre = find(frame)
            if centre:
                report(ground, centre, frame.shape)
                sent += 1
            relay(ground, telemetry, round((now - start) * 1000))
            if a.headless:
                if now - last_line >= 1:
                    print(summary(telemetry, now)[0], "|", f"{sent} detections sent")
                    last_line = now
                time.sleep(1 / 30)
            else:
                cv2.imshow("overlay", hud(frame, telemetry, now, centre))
                if cv2.waitKey(30) & 0xFF == 27:
                    break
    except KeyboardInterrupt:
        pass
    cap.release()
    if not a.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
