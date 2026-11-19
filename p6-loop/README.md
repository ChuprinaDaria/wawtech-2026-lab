# Project 6: close the loop

A detection that stays on the drone is worth nothing. Here three small programs make the whole road: a toy
drone says where it is, an overlay draws that on the video and sends every detection down the link, and a
ground station shows the drone and the detection side by side.

## Run it

Three terminals, in this order:

```bash
uv run python p6-loop/ground.py
uv run python p6-loop/toy_drone.py
uv run python p6-loop/overlay.py
```

The overlay opens a window; Esc closes it. On a machine without a screen add `--headless`. Ctrl-C stops the
other two. Everything stays on your computer: the programs talk through the address 127.0.0.1.

## What you should see

In the window: the practice clip, a line for the horizon, tilted because the drone is banked into its turn,
a strip on top with the height, the heading and the age of the telemetry, and a ring on the ball with its
angles from the camera axis.

In the terminal of the ground station, twice a second:

```
drone 50.00069 20.00029  height 60 m  heading 105  |  target 13.2 deg right, 11.2 deg down, 0.0 s ago  |  71 detections
drone 50.00068 20.00035  height 60 m  heading 108  |  target 20.6 deg right, 0.2 deg up, 0.0 s ago  |  85 detections
```

The drone speaks MAVLink, the language of real autopilots: `GLOBAL_POSITION_INT` for the position,
`ATTITUDE` for roll, pitch and heading. A detection travels as `LANDING_TARGET`, the message MAVLink has for
"a camera sees a target over there".

## Now change it

1. **Pixels on target, live.** The overlay knows the height. Take the formula of project 3 and write into the
   top strip how many pixels a 1.8 m target gets in the middle of the frame, for a camera that looks 60
   degrees from straight down. Passed when the number changes as you change `height` in `toy_drone.py`.
2. **Lose packets.** `uv run python p6-loop/toy_drone.py --loss 0.5`, then `--loss 0.95`. Watch the age of
   the telemetry in the overlay. After one second it calls the telemetry lost, and still sends detections.
   Passed when you have decided what a detection is worth without a position, and the overlay does what you
   decided.
3. **A real autopilot.** Replace the toy with the simulator of ArduPilot, SITL: follow
   https://ardupilot.org/dev/docs/sitl-simulator-software-in-the-loop.html and send its telemetry to UDP
   port 14550 of your computer. The overlay and the ground station stay as they are. Passed when the height in
   the overlay follows the take-off of the simulated drone. This task was not run by us, and no container is
   shipped for it: there is no official ready image, and we will not hand you one we have not checked.

## Done when

The detection appears on the ground station, next to the position of the drone.

## Read

Chapters 12, 13 and 14 of [The whole picture](https://chuprinadaria.github.io/wawtech-2026-roadmap/).

## Inside

`toy_drone.py` flies a circle and sends telemetry. `overlay.py` listens on port 14550, finds the ball with the
tracker of project 2, draws, and sends to port 14551. `ground.py` listens there and prints.

Tested on: Linux x86_64, Windows and macOS on Apple Silicon, by automated tests: the three programs talk to
each other without a window. The window of the overlay was not checked by a person yet.
