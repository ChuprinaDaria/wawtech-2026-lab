# Project 2: classic vision, twice

No neural network and no training. A bright object is followed with three operations that are older than
most of us: pick the pixels of one colour, wipe away the specks, take the centre of what is left. Then the
same thing is written in C++, and the two are compared.

## Run it

```bash
uv run python p2-classic/track.py
```

With a webcam, hold up something orange: `uv run python p2-classic/track.py --source 0`. Esc closes the window.

The C++ version is built in a container, so you install Docker and nothing else:

```bash
docker build -t lab-track p2-classic/cpp
docker run --rm -v "$PWD/data:/data:ro" lab-track /data/ball.mp4
```

In PowerShell on Windows write `${PWD}` instead of `$PWD`.

## What you should see

One line per frame of `data/ball.mp4`: the number of the frame and the centre of the ball in pixels.

```
0 60.0 180.0
1 66.0 191.9
...
89 549.9 131.2
90 frames, found in 90, 1.55 ms per frame
```

The path of the ball is saved as a picture in `runs/track.png`. The C++ version prints the same lines.

## Now change it

1. **Another colour.** Make a clip with a green ball:
   `uv run python p2-classic/make_clip.py --colour 60 220 60 --out runs/green.mp4`. The tracker finds nothing
   in it. Give it another range with `--low` and `--high`: three numbers each, hue, saturation, value.
   Passed when the green ball is followed in every frame. Then find the range for an object of your own in
   front of the webcam.
2. **Smooth the path.** In front of a webcam the centre trembles. In `track.py`, average the last five
   positions before drawing them. Passed when the path is calm, and you can show what you paid for it: move
   the object fast and look where the ring is.
3. **Time both versions.** Each prints its milliseconds per frame after the last line. Passed when you know
   which one is faster and by how much, and can say where the time goes that neither of them counts.

## Done when

Both versions print the same coordinates on `data/ball.mp4`, and you know which one is faster:

```bash
uv run python p2-classic/track.py > python.txt
docker run --rm -v "$PWD/data:/data:ro" lab-track /data/ball.mp4 > cpp.txt
uv run python p2-classic/same.py python.txt cpp.txt
```

## Read

Chapters 4 and 6 of [The whole picture](https://chuprinadaria.github.io/wawtech-2026-roadmap/).

## Inside

`track.py`: the function `find` is the whole method, six lines. `cpp/track.cpp` is the same in C++, built with
`cpp/CMakeLists.txt` inside `cpp/Dockerfile`. `make_clip.py` makes the practice clip, so the true path of the
ball is known to the pixel. `same.py` compares two outputs.

Tested on: Linux x86_64, Windows and macOS on Apple Silicon, by automated tests, for the Python version. The
C++ version is built and compared with the Python one on Linux.
