"""Project 6: the toy drone, the overlay and the ground station, talking over the loopback, with no window."""
import math
import socket
import threading
import time

import numpy as np
import pytest

import ground
import overlay
import toy_drone
from pymavlink import mavutil


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def link_pair():
    port = free_port()
    listener = mavutil.mavlink_connection(f"udpin:127.0.0.1:{port}")
    sender = mavutil.mavlink_connection(f"udpout:127.0.0.1:{port}", source_system=1)
    return sender, listener


def until(done, step, timeout=3.0):
    end = time.time() + timeout
    while not done():
        assert time.time() < end, "nothing arrived in time"
        step()
        time.sleep(0.01)


def metres_from_home(s):
    north = (s["lat"] - toy_drone.HOME[0]) * toy_drone.METRES_PER_DEGREE
    east = (s["lon"] - toy_drone.HOME[1]) * toy_drone.METRES_PER_DEGREE * math.cos(math.radians(toy_drone.HOME[0]))
    return north, east


def test_the_toy_drone_flies_a_circle():
    start, quarter, full = toy_drone.state(0), toy_drone.state(15), toy_drone.state(60)
    assert metres_from_home(start) == pytest.approx((80, 0), abs=1e-6)
    assert metres_from_home(quarter) == pytest.approx((0, 80), abs=1e-6)
    assert metres_from_home(full) == pytest.approx((80, 0), abs=1e-6)
    assert start["height"] == quarter["height"] == 60
    assert math.degrees(start["yaw"]) == pytest.approx(90)   # north of home, flying east
    assert 0 < math.degrees(start["roll"]) < 10              # banked into the turn, gently


def test_telemetry_crosses_the_link():
    sender, listener = link_pair()
    sent = toy_drone.state(3.0)
    toy_drone.send(sender, sent, 3000)
    telemetry = overlay.Telemetry()
    until(lambda: telemetry.height is not None and telemetry.roll is not None,
          lambda: overlay.listen(listener, telemetry, time.time()))
    assert telemetry.height == pytest.approx(60)
    assert telemetry.lat == pytest.approx(sent["lat"], abs=1e-6) and telemetry.lon == pytest.approx(sent["lon"], abs=1e-6)
    assert telemetry.yaw == pytest.approx(sent["yaw"], abs=1e-5) and telemetry.roll == pytest.approx(sent["roll"], abs=1e-5)


def test_lost_messages_never_arrive_and_the_age_grows():
    sender, listener = link_pair()
    toy_drone.send(sender, toy_drone.state(1.0), 1000, loss=1.0)
    telemetry = overlay.Telemetry()
    time.sleep(0.2)
    overlay.listen(listener, telemetry, time.time())
    assert telemetry.seen is None and telemetry.age(time.time()) is None
    assert overlay.summary(telemetry, 0)[0] == "no telemetry yet"
    telemetry.update(FakeAttitude(), now=100.0)
    assert telemetry.age(102.5) == 2.5
    assert overlay.summary(telemetry, 100.2)[1] and "LOST" in overlay.summary(telemetry, 102.5)[0]


class FakeAttitude:
    roll, pitch, yaw = 0.1, -0.03, 1.5

    def get_type(self):
        return "ATTITUDE"


def test_a_pixel_becomes_an_angle_from_the_camera_axis():
    assert overlay.angles(320, 180, 640, 360) == (0, 0)
    right, down = overlay.angles(640, 360, 640, 360)
    assert math.degrees(right) == pytest.approx(30) and 0 < down < right  # the edge of a 60 degree view
    assert overlay.angles(0, 0, 640, 360)[0] == pytest.approx(-right)


def test_the_overlay_draws_without_a_window():
    frame = np.zeros((360, 640, 3), np.uint8)
    telemetry = overlay.Telemetry()
    empty = overlay.hud(frame.copy(), telemetry, 100.0)
    telemetry.update(FakeAttitude(), now=100.0)
    fresh = overlay.hud(frame.copy(), telemetry, 100.1, centre=(400, 200))
    stale = overlay.hud(frame.copy(), telemetry, 105.0, centre=(400, 200))
    assert fresh.shape == frame.shape
    assert (empty != fresh).any() and (fresh != stale).any() and (empty != frame).any()


def test_a_detection_reaches_the_ground_next_to_the_position():
    sender, listener = link_pair()
    telemetry = overlay.Telemetry()
    telemetry.lat, telemetry.lon, telemetry.height, telemetry.yaw = 50.0005, 20.0, 60.0, math.radians(90)
    overlay.relay(sender, telemetry, 1000)
    overlay.report(sender, (480, 180), (360, 640, 3))
    picture = ground.Picture()
    assert ground.line(picture, time.time()) == "waiting for the drone"

    def step():
        msg = listener.recv_match(blocking=True, timeout=0.2)
        if msg is not None:
            picture.update(msg, time.time())

    until(lambda: picture.detections == 1 and picture.lat is not None, step)
    assert picture.angle_x == pytest.approx(overlay.angles(480, 180, 640, 360)[0], abs=1e-6) and picture.angle_y == 0
    text = ground.line(picture, time.time())
    assert "height 60 m" in text and "heading 090" in text and "deg right" in text and "1 detections" in text


def test_the_whole_loop_headless():
    """Drone -> overlay -> ground, each in its own thread, for two seconds."""
    drone_port, ground_port = free_port(), free_port()
    listener = mavutil.mavlink_connection(f"udpin:127.0.0.1:{ground_port}")
    threads = [
        threading.Thread(target=overlay.main, args=(["--headless", "--seconds", "2", "--listen", f"udpin:127.0.0.1:{drone_port}",
                                                     "--to", f"udpout:127.0.0.1:{ground_port}"],)),
        threading.Thread(target=toy_drone.main, args=(["--seconds", "2", "--to", f"udpout:127.0.0.1:{drone_port}"],)),
    ]
    for t in threads:
        t.start()
    picture, end = ground.Picture(), time.time() + 4
    while time.time() < end and not (picture.detections > 5 and picture.height is not None):
        msg = listener.recv_match(blocking=True, timeout=0.2)
        if msg is not None:
            picture.update(msg, time.time())
    for t in threads:
        t.join()
    assert picture.detections > 5 and picture.height == pytest.approx(60)
    assert math.hypot(*metres_from_home(dict(lat=picture.lat, lon=picture.lon))) == pytest.approx(80, abs=1)
