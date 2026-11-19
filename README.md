# The whole picture: the lab

Six home projects from the roadmap [The whole picture](https://chuprinadaria.github.io/wawtech-2026-roadmap/),
ready to run: the code, the data and the libraries are already here. Each folder starts with one command,
shows a result at once and gives you three things to change yourself.

## Start

1. Install `uv`, the tool that installs Python and every library for you:
   https://docs.astral.sh/uv/getting-started/installation/
2. Get this repository: `git clone` it, or press **Code** and then **Download ZIP** on GitHub.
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
| `p1-board/` | a board in the browser | not yet |
| `p2-classic/` | classic vision, twice: Python and C++ | not yet |
| `p3-pixels/` | how many pixels: the calculator and the map of the frame | not yet |
| `p4-detector/` | your own detector | not yet |
| `p5-fit/` | make it fit: ONNX, quantisation, timing | not yet |
| `p6-loop/` | close the loop: telemetry over video | not yet |

## Licences

Code: AGPL-3.0, see `LICENSE`. The reason is plain: the detector weights and the training library come from
Ultralytics under that licence. Texts: CC BY 4.0. Models keep the licences of their authors, see
`models/CREDITS.md`.

Українською: [README.uk.md](README.uk.md).
