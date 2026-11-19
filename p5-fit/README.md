# Project 5: make it fit

A trained model keeps every number in 32 bits. A small board would rather have 8. You take the cow detector
of project 4, squeeze it, and measure what you won and what you paid: megabytes, milliseconds, accuracy.

## Run it

```bash
uv run python p5-fit/fit.py --all
```

It takes about a minute and needs no training libraries.

## What you should see

```
network input 640 px, calibrated on 32 photos

                       megabytes  ms per tile  tiles per second  precision  recall    F1    AP
float, 32 bit               10.3           42              23.7       0.88    0.96  0.92  0.95
8 bit, head in float         3.9           42              23.7       0.89    0.94  0.92  0.95
8 bit, every layer           3.6           40              24.7       0.00    0.00  0.00  0.00
```

Your milliseconds will differ, the rest should not. Three things to read in the table:

- **Megabytes.** The 8-bit model is 2.6 times smaller, and it finds the same cows.
- **Milliseconds.** Smaller is not automatically faster. On the desktop processor that produced this table
  both models run at the same speed: 8-bit arithmetic pays off only where the processor has instructions
  for it. Measure on the board you are going to fly.
- **The last row.** Quantise every layer and the model finds nothing at all. The last block of the network,
  the head, puts box coordinates up to 640 next to scores between 0 and 1. Eight bits give 256 steps for
  the whole range, so every score lands on the same step. Leave the head in floats and the boxes come back.

The 8-bit model is saved as `runs/fit/cows-n-int8.onnx` and works in the stage demo, mode 3.

## Now change it

1. **Another input size.** `uv run python p5-fit/fit.py --imgsz 480`, then `--imgsz 320`. Every tile is
   shrunk before it goes into the network. Passed when you can say how many pixels a cow has left at each
   size, and at which size recall starts to pay for the speed.
2. **Another calibration set.** The quantiser looks at a few pictures to learn the range of every layer.
   Give it noise instead: `--calib noise`. Then give it black frames: `--calib black`. One of the two works
   as well as real photos, the other ruins the model. Passed when you can say what the quantiser needs from
   the calibration pictures, and why cows are not it.
3. **A real board.** Run the same command on a Raspberry Pi, or on the oldest laptop you can find. Passed
   when you have the table for that machine and can say whether 8 bits paid off there.

## Done when

You have a table of megabytes, tiles per second and accuracy for the float model and the 8-bit one, and one
sentence on which of the two you would put on the board.

## Read

Chapter 10 of [The whole picture](https://chuprinadaria.github.io/wawtech-2026-roadmap/).

## Inside

`fit.py` measures a model, writes an 8-bit copy with ONNX Runtime and measures again. It takes its accuracy
numbers from `p4-detector/worst.py`, on the same sixteen held-out photos.

Tested on: Linux x86_64, Windows and macOS on Apple Silicon, by automated tests. Not measured on a
Raspberry Pi: that is task 3.
