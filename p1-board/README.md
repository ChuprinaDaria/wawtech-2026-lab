# Project 1: a board in the browser

Nothing to buy and nothing to burn. An ESP32 runs in the Wokwi simulator: it blinks an LED through a
resistor, finds a motion sensor on the I2C bus and prints its readings over a serial port, while a logic
analyser watches the wires.

## Run it

1. Open the MicroPython example for the ESP32 in Wokwi: https://wokwi.com/projects/305452627045384768
2. Replace everything in the tab `main.py` with the file `p1-board/main.py`, and everything in the tab
   `diagram.json` with `p1-board/diagram.json`.
3. Press the green button with the triangle.

## What you should see

The LED changes state twice a second. The serial monitor under the picture prints the address of every
device on the bus once, then a line of readings with every blink:

```
devices on the bus: ['0x68']
a 0.00 0.00 1.00 g  w 0.0 0.0 0.0 dps
```

Click the sensor while the simulation runs: Wokwi shows sliders for acceleration and rotation. Move them
and watch the lines follow. The `a` numbers are acceleration in g, the `w` numbers rotation in degrees per
second.

Stop the simulation and the logic analyser hands you a file, `wokwi-logic.vcd`. Open it in PulseView or
GTKWave. Its four channels are the second serial port, the two wires of the I2C bus and the LED.

## Now change it

1. **Another frequency.** Make the LED blink five times a second. Passed when it does, and you can say what
   else in the output changed with it and why.
2. **Find the sensor by its address.** In `diagram.json` add a wire from the pin `AD0` of the sensor to `3V3`.
   Start again: the program stops with an error. Read the first line it printed. Passed when you can name
   the new address, say how you found it, and the readings are back.
3. **A second sensor.** Add one more `wokwi-mpu6050` to the diagram, on the same two wires, with its `AD0`
   on `3V3`, and print the readings of both. Passed when two lines come out every blink, and you can say
   why two devices can share two wires.

## Done when

You can name the address of your sensor and say what every wire in the diagram carries. With the logic
analyser file open, you can point at that address on the wire.

## Read

Chapter 11 of [The whole picture](https://chuprinadaria.github.io/wawtech-2026-roadmap/).

## Inside

`main.py` is the program of the board, in MicroPython. `diagram.json` is the wiring: the board, the LED with
its resistor, the sensor, the logic analyser.

Tested: automated tests run the program against stand-ins for the hardware and check every wire of the
diagram against the pin lists of Wokwi. It has not been run in Wokwi by a person yet.
