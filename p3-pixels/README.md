# Project 3: how many pixels

A model never sees a vehicle. It sees a number of pixels, and that number is fixed before take-off by four
things: the height, the angle of the camera, the lens and the size of the target. Count it before you train.

## Run it

```bash
uv run python p3-pixels/pixels.py --height 100 --ona 60
uv run python p3-pixels/bricks.py --height 50 --ona 70 --roll 15
uv run python p3-pixels/check_thermal.py
```

## What you should see

The calculator answers in four lines. ONA is the angle of the camera from straight down: 0 looks at the
ground under the drone, 90 looks at the horizon.

```
focal length 1109 px, slant range 200 m, one pixel covers 18 cm
nose-on 1.8 m:  10.0 px  a small object: a detector on tiles with a head for small scales
side-on 4.5 m:  24.9 px  an object: an ordinary detector, and a box you can track
range for 8 / 16 / 32 px on the narrow side: 249 m, 125 m, 62 m
```

`bricks.py` cuts the frame into bricks and counts the pixels in the middle of each. It prints the map and
saves it as a picture in `runs/bricks.png`: pink is a dot, violet a small object, mint an object. The top of
the frame is far, the bottom is near, so one number for the whole frame lies.

`check_thermal.py` takes 280 real thermal frames from a drone. The height and the camera angle are written
in every file name, so the formula can be checked against the boxes people drew around the cars:

```
      date height  cars predicted measured  ratio plain box
2021-01-16     60    44      44.1     43.1   0.98      73.5
2021-01-16     70    27      37.8     38.0   1.01      82.0
2021-01-20     60    19      44.1     68.6   1.55      78.5
2021-01-21    100    57      26.5     41.8   1.60      82.0
```

On one day of flights the formula is right within two percent. On the other days the cars are one and a
half times larger than it says. That is the third task.

## Now change it

1. **Your camera, your target.** Find the field of view of your phone camera and the width of its photos,
   and give them to `pixels.py` as `--hfov` and `--width`. Photograph a door from 2, 5 and 10 metres. For a
   level photo the distance goes into `--height` and `--ona` is 0. Passed when the width you count in the
   photo is within ten percent of the prediction.
2. **The height where a car stops being an object.** The thermal camera of the dataset is 640 px wide with a
   field of view of 24.6 degrees. Find the height at which a car nose-on drops under 16 px when the camera
   looks straight down, then at 60 degrees from straight down. Passed when you can name both heights and
   show the second one on the map: `bricks.py --width 640 --frame-height 512 --hfov 24.6 --ona 60`.
3. **Where the formula and the data part ways.** Look at the `ratio` column. A mistake of a fixed number of
   metres in the height would give a different ratio at 60 m and at 130 m. The ratio stays the same. What
   does that leave? Try `--focal 2200` and `--by height`. Then look at the last column: a plain box around a
   car parked at an angle is almost twice as wide as the car. Passed when you can say which of the four
   numbers you would not trust on those days, and why you measure with turned boxes.

## Done when

For the flights of 2021-01-16 the predicted and the measured width of a car agree within ten percent, and you
can explain the other days in one sentence.

## Read

Chapter 5 of [The whole picture](https://chuprinadaria.github.io/wawtech-2026-roadmap/), the pages
"Pixels on target" and "The frame is not one number".

## Inside

`pixels.py` is the formula, three lines of arithmetic. `bricks.py` runs it for every brick of the frame.
`check_thermal.py` reads the file names and the boxes of `data/thermal-cars`, a slice of the HIT-UAV dataset:
see `data/CREDITS.md`.

Tested on: Linux x86_64, Windows and macOS on Apple Silicon, by automated tests.
