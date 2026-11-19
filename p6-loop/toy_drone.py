"""A toy drone. It flies a circle at a steady height and says where it is, ten times a second, in MAVLink:
the same three messages a real autopilot sends.

  uv run python p6-loop/toy_drone.py
  uv run python p6-loop/toy_drone.py --loss 0.5    lose half of the messages on the way
"""
import os

os.environ.setdefault("MAVLINK20", "1")  # speak MAVLink 2, as current autopilots do

import argparse
import math
import random
import time

from pymavlink import mavutil

HOME = (50.0, 20.0)       # latitude and longitude of the take-off point, degrees
HOME_ABOVE_SEA = 200.0    # metres
METRES_PER_DEGREE = 111_320


def state(t, radius=80.0, height=60.0, period=60.0):
    """Where the drone is t seconds after take-off: on a circle around home, nose along the path,
    banked into the turn as a real airframe would be."""
    a = 2 * math.pi * t / period
    north, east = radius * math.cos(a), radius * math.sin(a)
    speed = 2 * math.pi * radius / period
    return dict(lat=HOME[0] + north / METRES_PER_DEGREE,
                lon=HOME[1] + east / (METRES_PER_DEGREE * math.cos(math.radians(HOME[0]))),
                height=height,
                roll=math.atan(speed * speed / (radius * 9.81)),
                pitch=math.radians(-2),
                yaw=(a + math.pi / 2) % (2 * math.pi))  # 0 is north, a quarter turn is east


def send(link, s, ms, loss=0.0, rng=random):
    """One round of telemetry. With loss, each message has that chance of never leaving."""
    def goes():
        return rng.random() >= loss

    if goes():
        link.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_QUADROTOR, mavutil.mavlink.MAV_AUTOPILOT_GENERIC, 0, 0,
                                mavutil.mavlink.MAV_STATE_ACTIVE)
    if goes():
        # Position goes as integers: degrees times ten million, millimetres, hundredths of a degree.
        link.mav.global_position_int_send(ms, round(s["lat"] * 1e7), round(s["lon"] * 1e7),
                                          round((HOME_ABOVE_SEA + s["height"]) * 1000), round(s["height"] * 1000),
                                          0, 0, 0, round(math.degrees(s["yaw"]) * 100) % 36000)
    if goes():
        link.mav.attitude_send(ms, s["roll"], s["pitch"], s["yaw"], 0, 0, 0)  # radians


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--to", default="udpout:127.0.0.1:14550", help="where the telemetry goes")
    p.add_argument("--rate", type=float, default=10, help="rounds of telemetry per second")
    p.add_argument("--loss", type=float, default=0.0, help="share of messages lost on the way, 0 to 1")
    p.add_argument("--seconds", type=float, default=None, help="stop after this long; fly until Ctrl-C when left out")
    a = p.parse_args(argv)

    link = mavutil.mavlink_connection(a.to, source_system=1, source_component=1)
    rng = random.Random(0)
    start = time.time()
    print(f"flying a circle, telemetry to {a.to}, {a.rate:g} times a second. Ctrl-C lands.")
    try:
        while a.seconds is None or time.time() - start < a.seconds:
            t = time.time() - start
            send(link, state(t), round(t * 1000), a.loss, rng)
            time.sleep(1 / a.rate)
    except KeyboardInterrupt:
        pass
    print("landed")


if __name__ == "__main__":
    main()
