"""An ESP32 in MicroPython: blink an LED, find a motion sensor on the I2C bus, print its readings over UART.

This file runs on the board, not on your computer. In the Wokwi simulator it starts by itself: see README.
"""
import struct
import time

from machine import I2C, UART, Pin

LED_PIN = 2               # the LED, through a resistor
SDA_PIN, SCL_PIN = 21, 22  # the two wires of the I2C bus: data and clock
UART_TX, UART_RX = 17, 16  # the second serial port, the one the logic analyser watches
BLINK_MS = 500

MPU = 0x68                 # the address of the MPU6050 on the bus
PWR_MGMT_1 = 0x6B          # the register that wakes the sensor up
ACCEL_XOUT_H = 0x3B        # the first of 14 bytes: acceleration, temperature, rotation


def scan(i2c):
    """Every device that answers on the bus, as hexadecimal addresses."""
    return [hex(address) for address in i2c.scan()]


def wake(i2c):
    """The sensor starts asleep. Writing zero to its power register wakes it."""
    i2c.writeto_mem(MPU, PWR_MGMT_1, b"\x00")


def read(i2c):
    """Acceleration in g and rotation in degrees per second, three axes each."""
    raw = struct.unpack(">hhhhhhh", i2c.readfrom_mem(MPU, ACCEL_XOUT_H, 14))  # seven signed 16-bit numbers
    accel = tuple(value / 16384 for value in raw[0:3])  # 16384 counts per g at the default range
    gyro = tuple(value / 131 for value in raw[4:7])     # 131 counts per degree per second
    return accel, gyro


def line(accel, gyro):
    return "a %.2f %.2f %.2f g  w %.1f %.1f %.1f dps" % (accel + gyro)


def step(led, i2c, uart):
    """One turn of the loop: flip the LED, read the sensor, send the line out."""
    led.value(not led.value())
    text = line(*read(i2c))
    uart.write(text + "\r\n")
    return text


def main():
    led = Pin(LED_PIN, Pin.OUT)
    i2c = I2C(0, sda=Pin(SDA_PIN), scl=Pin(SCL_PIN), freq=400000)
    uart = UART(2, baudrate=115200, tx=UART_TX, rx=UART_RX)
    print("devices on the bus:", scan(i2c))
    wake(i2c)
    while True:
        print(step(led, i2c, uart))  # the same line also goes to the serial monitor
        time.sleep_ms(BLINK_MS)


if __name__ == "__main__":
    main()
