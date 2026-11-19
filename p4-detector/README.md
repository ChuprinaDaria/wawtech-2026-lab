# Project 4: your own detector

Cows in a cattle yard, seen from a drone: 78 photos, 2330 boxes. A nano detector learns them in a few
minutes on a free graphics card. Then comes the part that teaches: reading where it fails.

## Run it

A trained model is already in `models/cows-n.onnx`, so these two need no training:

```bash
uv run python p4-detector/tiles.py
uv run python p4-detector/worst.py
```

To train your own, open
[`train.ipynb` in Colab](https://colab.research.google.com/github/ChuprinaDaria/wawtech-2026-lab/blob/main/p4-detector/train.ipynb):
it runs the same scripts on a free graphics card. Or train on your own machine:

```bash
uv sync --extra train
uv run python p4-detector/train.py --epochs 3
```

Three passes over the data show that the loop turns: about six minutes on a six-core desktop processor.
The full sixty take about twelve minutes on a graphics card and about two hours without one.

## What you should see

`tiles.py` counts pixels on the real boxes:

```
2330 cows on 78 frames of 1600x1200
whole frame squeezed to 640 px: the narrow side of a cow is 11 px (median)
tiles of 640 px:               the narrow side of a cow is 28 px (median)
tiles per frame: 6, starting at x [0, 480, 960] and y [0, 560]
```

`worst.py` checks the model on sixteen photos it never saw in training:

```
16 held-out frames, tile by tile, confidence threshold 0.25
found 466, missed 20, false alarms 61
precision 0.88  recall 0.96  F1 0.92  average precision 0.95
the twenty worst tiles: runs/worst.png
```

Open `runs/worst.png`. Mint is a cow that was found, pink a cow that was missed, yellow a box with no cow
under it. Look at what the yellow boxes sit on: a pickup truck, a feed tank, a shadow by a fence. Nobody
told the model that these are not cows, because nobody labels what is absent.

Now give the same model the whole frame squeezed to 640 px, the way a network would get it without tiles:
`uv run python p4-detector/worst.py --no-tiles`. Recall falls from 0.96 to 0.71. The model is the same. The
cows lost their pixels.

## Now change it

1. **Train without tiles.** `uv run python p4-detector/train.py --no-tiles --name whole`, then
   `uv run python p4-detector/worst.py --model runs/whole/cows-n.onnx --no-tiles`. Passed when you can
   explain the gap between the two models with the two numbers that `tiles.py` printed.
2. **Deal the photos out at random.** The lab holds out the last sixteen photos of the flight.
   `uv run python p4-detector/train.py --split random --name random` holds out sixteen at random instead.
   Ask the new model twice. First `uv run python p4-detector/worst.py --model runs/random/cows-n.onnx`: it
   misses almost nothing. Then add `--split random`: precision drops, and `runs/worst.png` is full of yellow
   boxes from one photo, `DJI_0305`. Look at what is under them. Passed when you can say why the first
   result is too good to be true, who is wrong in the second one, the model or the labels, and which
   result you would show to a customer.
3. **Go on with thermal cars.** Take the cow model and keep training it on other data:
   `uv run python p4-detector/train.py --data thermal --weights runs/cows/weights/best.pt --name thermal`.
   Then ask it about cows again: `uv run python p4-detector/worst.py --model runs/thermal/thermal-n.onnx`.
   Passed when you can say what happened to the cows, and what you would do to keep both.

## Done when

You have one page, `runs/worst.png`, with the counts and twenty tiles your own model got wrong, and you can
name the kind of place where it fails.

## Read

Chapters 7, 8 and 9 of [The whole picture](https://chuprinadaria.github.io/wawtech-2026-roadmap/).

## Inside

`tiles.py` cuts frames into tiles and puts the detections back together. `score.py` decides which box found
which cow. `train.py` is the only file that needs the training libraries. `worst.py` reads the mistakes.
`train.ipynb` calls the same scripts in Colab.

All the photos show one yard on one day, see `data/CREDITS.md`. The numbers above say how well the model
knows this yard. They say nothing about another farm.

Tested on: Linux x86_64, Windows and macOS on Apple Silicon, by automated tests. Training was run on Linux
with a graphics card. The notebook has not been run in Colab yet.
