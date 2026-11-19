# The stage demo

Three live demos from the workshop: one webcam, three models, the same pipeline every time.
Camera frame, resize, neural network, boxes with a class and a confidence.

## Run it

```bash
uv run python demo/demo.py
```

No webcam? Give it a video file, it plays in a loop: `uv run python demo/demo.py --source clip.mp4`.

## What you should see

A window with your camera picture and a panel on the left. The keys are digits and symbols, so they work in
any keyboard layout.

| Key | Action |
|---|---|
| `1` `2` `3` | mode: raised hands, hand gestures, detector |
| `-` `=` | confidence threshold down / up |
| `7` | network input 640, 960, 1280 |
| `8` | also show what fell below the threshold |
| `9` | show the image exactly as the network receives it |
| `0` | mirror the picture |
| `Space` | reset the counters |
| `Enter` | fullscreen |
| `Esc` | quit |

The strip at the bottom is the whole pipeline in numbers:
`input 640x384 | network 42 ms | 300 candidates -> 3 kept`.

Nothing is recorded or sent anywhere: a frame lives in memory for one turn of the loop.

## Now change it

1. **Move the threshold.** In mode 2 show a hand and press `-` and `=`. Find the value where the hand
   disappears. Passed when you can say why 0.5 is a choice and not a law.
2. **Make the network see further.** In mode 1 step back until you are no longer found, then press `7`.
   Passed when you can name what the larger input cost you: look at the milliseconds.
3. **Bring your own detector.** Start mode 3 with another model:
   `uv run python demo/demo.py --detector path/to/your.onnx`. Passed when your own class names appear on the
   boxes. Project 4 gives you such a model.

## Done when

You can explain every number in the bottom strip to someone else.

## Read

Chapters 7, 9 and 10 of [The whole picture](https://chuprinadaria.github.io/wawtech-2026-roadmap/).

## Inside

`yolo_onnx.py` is the whole on-device pipeline in about a hundred lines. `hands.py` is the voting rule,
`gestures.py` wraps the hand model, `draw.py` is all the drawing.

Tested on: Linux x86_64, Windows and macOS on Apple Silicon, by automated tests.
