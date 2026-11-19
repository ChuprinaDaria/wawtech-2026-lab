# The whole picture: the lab

Six home projects from the roadmap [The whole picture](https://chuprinadaria.github.io/wawtech-2026-roadmap/),
ready to run: the code, the data and the libraries are already here. Each folder starts with one command,
shows a result at once and gives you three things to change yourself.

## Start

1. Install `uv`, the tool that installs Python and every library for you:
   https://docs.astral.sh/uv/getting-started/installation/
2. Get this repository: `git clone` it, or press **Code** and then **Download ZIP** on GitHub.
   It is about 110 MB: the photos are inside.
3. In the folder of the repository run:

```bash
uv sync
uv run python demo/demo.py
```

The first command downloads Python 3.12 and the libraries, about half a gigabyte, once.

Works on Linux, Windows and Macs with Apple Silicon. Intel Macs are not supported: two of the libraries are
no longer built for them.

## What is here

| Folder | What it is | State |
|---|---|---|
| `demo/` | the three live demos from the workshop: raised hands, hand gestures, a detector | ready |
| `p1-board/` | a board in the browser: an ESP32 in the Wokwi simulator, an LED, a sensor on I2C | ready, not yet run in Wokwi by a person |
| `p2-classic/` | classic vision, twice: a colour tracker in Python and in C++ | ready |
| `p3-pixels/` | how many pixels: the calculator, the map of the frame, a check on real thermal frames | ready |
| `p4-detector/` | your own detector: tiles, training, reading the mistakes | ready |
| `p5-fit/` | make it fit: 8-bit quantisation, megabytes and milliseconds before and after | ready |
| `p6-loop/` | close the loop: a toy drone, telemetry over video, a ground station | ready |

Every folder has its own README with the same five parts: run it, what you should see, three things to
change, done when, what to read. Whatever the scripts write goes to `runs/`, which git ignores.

## Data and models

`data/` holds two small slices of public datasets: 78 drone photos of cows with 2330 boxes, and 280 thermal
frames from a drone with cars, people and bicycles. The short clip `ball.mp4` is made by project 2. `models/` holds ready weights, among them a cow detector
trained by project 4, so projects 4 and 5 start without any training. Sources, authors and licences are in
`data/CREDITS.md` and `models/CREDITS.md`.

## Training

Only project 4 trains, and only if you want it to. Two ways:

- open `p4-detector/train.ipynb` in Google Colab and train on a free graphics card in a few minutes;
- or add the training libraries to your own machine, about 300 MB more: `uv sync --extra train`.

## Licences

Code: AGPL-3.0, see `LICENSE`. The reason is plain: the detector weights and the training library come from
Ultralytics under that licence. Texts: CC BY 4.0. Models and data keep the licences of their authors, see
`models/CREDITS.md` and `data/CREDITS.md`.

Українською: [README.uk.md](README.uk.md).
