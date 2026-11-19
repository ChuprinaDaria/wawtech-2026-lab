"""Project 1: the board program, run here against stand-ins for the hardware, and the wiring diagram."""
import importlib.util
import json
import struct
import sys
import types
from pathlib import Path

import pytest

BOARD = Path(__file__).resolve().parent.parent / "p1-board"


class FakePin:
    OUT = 1

    def __init__(self, number, mode=None):
        self.number, self.state = number, 0

    def value(self, new=None):
        if new is None:
            return self.state
        self.state = int(bool(new))


class FakeI2C:
    """A bus with one MPU6050 on it, lying flat and turning slowly."""

    def __init__(self, *args, **kwargs):
        self.written = []

    def scan(self):
        return [0x68]

    def writeto_mem(self, address, register, data):
        self.written.append((address, register, bytes(data)))

    def readfrom_mem(self, address, register, count):
        assert (address, register, count) == (0x68, 0x3B, 14)
        return struct.pack(">hhhhhhh", 0, -8192, 16384, 0, 131, -262, 0)


class FakeUART:
    def __init__(self, *args, **kwargs):
        self.sent = []

    def write(self, text):
        self.sent.append(text)


@pytest.fixture
def board(monkeypatch):
    machine = types.ModuleType("machine")
    machine.Pin, machine.I2C, machine.UART = FakePin, FakeI2C, FakeUART
    monkeypatch.setitem(sys.modules, "machine", machine)
    spec = importlib.util.spec_from_file_location("board_main", BOARD / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_sensor_is_found_at_its_address(board):
    assert board.scan(FakeI2C()) == ["0x68"]


def test_the_sensor_is_woken_up(board):
    i2c = FakeI2C()
    board.wake(i2c)
    assert i2c.written == [(0x68, 0x6B, b"\x00")]


def test_raw_bytes_become_g_and_degrees_per_second(board):
    accel, gyro = board.read(FakeI2C())
    assert accel == (0, -0.5, 1.0) and gyro == (1.0, -2.0, 0)
    assert board.line(accel, gyro) == "a 0.00 -0.50 1.00 g  w 1.0 -2.0 0.0 dps"


def test_one_turn_of_the_loop(board):
    led, i2c, uart = FakePin(2, FakePin.OUT), FakeI2C(), FakeUART()
    text = board.step(led, i2c, uart)
    assert led.value() == 1 and uart.sent == [text + "\r\n"]
    board.step(led, i2c, uart)
    assert led.value() == 0 and len(uart.sent) == 2


def test_the_program_uses_the_pins_the_diagram_wires(board):
    """The board prints its pins as D2, D21, D22; GPIO 17 is printed as TX2."""
    diagram = json.loads((BOARD / "diagram.json").read_text())
    wires = {frozenset(c[:2]) for c in diagram["connections"]}
    assert frozenset({f"esp:D{board.SDA_PIN}", "imu1:SDA"}) in wires
    assert frozenset({f"esp:D{board.SCL_PIN}", "imu1:SCL"}) in wires
    assert frozenset({f"esp:D{board.LED_PIN}", "r1:1"}) in wires and frozenset({"r1:2", "led1:A"}) in wires
    assert (board.UART_TX, board.UART_RX) == (17, 16) and frozenset({"esp:TX2", "logic1:D0"}) in wires


# Pin names as the Wokwi parts define them, read from the Wokwi documentation and element sources.
PINS = {
    "wokwi-esp32-devkit-v1": {"VIN", "GND.1", "GND.2", "3V3", "EN", "VN", "VP", "TX0", "RX0", "TX2", "RX2",
                              "D2", "D4", "D5", "D12", "D13", "D14", "D15", "D18", "D19", "D21", "D22", "D23",
                              "D25", "D26", "D27", "D32", "D33", "D34", "D35"},
    "wokwi-led": {"A", "C"},
    "wokwi-resistor": {"1", "2"},
    "wokwi-mpu6050": {"VCC", "GND", "SCL", "SDA", "XDA", "XCL", "AD0", "INT"},
    "wokwi-logic-analyzer": {"D0", "D1", "D2", "D3", "D4", "D5", "D6", "D7", "GND"},
}


def test_every_wire_ends_on_a_pin_that_exists():
    diagram = json.loads((BOARD / "diagram.json").read_text())
    assert diagram["version"] == 1
    parts = {part["id"]: part["type"] for part in diagram["parts"]}
    assert len(parts) == len(diagram["parts"]) and set(parts.values()) == set(PINS)
    for a, b, *_ in diagram["connections"]:
        for end in (a, b):
            part, pin = end.split(":")
            assert part == "$serialMonitor" and pin in ("RX", "TX") or pin in PINS[parts[part]], end
    grounded = {end for c in diagram["connections"] for end in c[:2] if "GND" in end}
    assert {"imu1:GND", "logic1:GND"} <= grounded and any(e.startswith("esp:GND") for e in grounded)
