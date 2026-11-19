"""WAWTech 2026 workshop demo: one webcam, three models, one pipeline.

  1  raised hands   body pose (17 keypoints); a hand counts when the wrist is above the shoulder
  2  hand gestures  hand type with confidence
  3  detector       any YOLO detector: box, class, confidence

Keys (they work in any keyboard layout):
  1 2 3   switch mode             - =     confidence threshold down / up
  7       network input 640, 960, 1280: larger sees the back rows, runs slower
  8       show what fell below the threshold
  9       show what the network sees
  0       mirror the picture      Space   reset the counters
  Enter   fullscreen              Esc     quit

Nothing is recorded or sent anywhere: a frame lives in memory for one turn of the loop.
"""
import argparse
import os
import time
from collections import deque
from pathlib import Path

# The window toolkit inside OpenCV complains about missing fonts it never uses.
os.environ.setdefault("QT_LOGGING_RULES", "default.warning=false")

import cv2
import numpy as np

import draw
from hands import hand_raised
from yolo_onnx import Yolo

try:
    from gestures import Gestures
except ImportError:  # mediapipe is optional: modes 1 and 3 work without it
    Gestures = None

MODELS = Path(__file__).resolve().parent.parent / "models"
WINDOW = "WAWTech demo"
SIZES = (640, 960, 1280)


class Demo:
    def __init__(self, args):
        self.pose = Yolo(args.pose, args.imgsz)
        self.detector = Yolo(args.detector, args.imgsz)
        self.gestures = Gestures(args.gestures) if Gestures else None
        self.level = args.level
        self.conf = args.conf
        self.mirror = args.mirror
        self.mode = 1
        self.show_rejected = False
        self.show_input = False
        # The counter shows the median of the last frames, so it does not flicker.
        self.raised = deque(maxlen=9)
        self.peak = 0
        self.fps = 0.0
        self.last = time.perf_counter()

    def key(self, k):
        if k in (ord("1"), ord("2"), ord("3")):
            self.mode = int(chr(k))
        elif k == ord("-"):
            self.conf = max(0.05, round(self.conf - 0.05, 2))
        elif k in (ord("="), ord("+")):
            self.conf = min(0.95, round(self.conf + 0.05, 2))
        elif k == ord("7"):
            for model in (self.pose, self.detector):
                model.imgsz = SIZES[(SIZES.index(model.imgsz) + 1) % len(SIZES)] if model.imgsz in SIZES else SIZES[0]
        elif k == ord("8"):
            self.show_rejected = not self.show_rejected
        elif k == ord("9"):
            self.show_input = not self.show_input
        elif k == ord("0"):
            self.mirror = not self.mirror
        elif k == ord(" "):
            self.raised.clear()
            self.peak = 0

    def step(self, frame):
        """Run the current mode on one frame and draw the result on it."""
        self.s = frame.shape[0] / 720  # drawing scale
        now = time.perf_counter()
        self.fps = 0.9 * self.fps + 0.1 / (now - self.last)
        self.last = now
        if self.mirror:
            frame = cv2.flip(frame, 1)

        info, legend = {1: self._hands, 2: self._gestures, 3: self._detector}[self.mode](frame)
        draw.status(frame, self.s, f"threshold {self.conf:.2f}  |  {self.fps:.0f} fps  |  {info}", legend)
        return frame

    def _hands(self, frame):
        s, res = self.s, self.pose(frame)
        keep = res.scores >= self.conf
        boxes, kpts = res.boxes[keep], res.keypoints[keep]
        if self.show_rejected:
            for box, score in zip(res.boxes[~keep], res.scores[~keep]):
                draw.box(frame, box, draw.MUTED, 1)
                draw.badge(frame, f"{score:.2f}", (box[0] + box[2]) / 2, box[1] - 8 * s, draw.MUTED, 0.5 * s)

        raised = 0
        for box, k in zip(boxes, kpts):
            draw.body(frame, k, float(np.clip((box[3] - box[1]) / 420, 0.35, 1.3)) * s)
            if hand_raised(k, self.level):
                raised += 1
                draw.box(frame, box, draw.OK, 2 * s)
                draw.badge(frame, "hand up", (box[0] + box[2]) / 2, box[1] - 10 * s, draw.OK, 0.6 * s)

        self.raised.append(raised)
        raised = int(np.median(self.raised))
        self.peak = max(self.peak, raised)
        people = len(boxes)
        rows = [("people", str(people), None, None), ("peak", str(self.peak), None, None)]
        draw.panel(frame, s, "1  RAISED HANDS", str(raised), draw.OK, "hands up right now", rows)
        self._inset(frame, res.net_input)
        return self._numbers(res, people), ()

    def _gestures(self, frame):
        s = self.s
        if not self.gestures:
            draw.panel(frame, s, "2  HAND GESTURES", "off", draw.ACCENT, "run: uv sync", [])
            return "mediapipe is not installed", ()
        t = time.perf_counter()
        hands = self.gestures(frame, self.mirror)
        ms = (time.perf_counter() - t) * 1000

        kept = 0
        for hand in hands:
            size = np.linalg.norm(hand.points.max(0) - hand.points.min(0))  # diagonal of the hand
            k = float(np.clip(size / 300, 0.4, 1.6)) * s
            label = f"{hand.side}  {hand.name} {hand.score:.2f}"
            where = hand.points[0, 0], hand.points[:, 1].max() + 34 * s
            if hand.score >= self.conf:
                kept += 1
                draw.hand(frame, hand.points, k)
                draw.badge(frame, label, *where, draw.SIDE.get(hand.side, draw.TEXT), 0.6 * s)
            elif self.show_rejected:
                draw.ghost(frame, hand.points, lambda img, pts: draw.hand(img, pts, k))
                draw.badge(frame, label, *where, draw.MUTED, 0.6 * s)

        if hands:
            top = hands[0]
            ok = top.score >= self.conf
            draw.panel(frame, s, "2  HAND GESTURES", f"{top.score:.2f}", draw.OK if ok else draw.ACCENT,
                       top.name if ok else f"{top.name}: below the threshold", [], meter=(top.score, self.conf))
        else:
            draw.panel(frame, s, "2  HAND GESTURES", "-", draw.MUTED, "show a hand to the camera", [])
        return f"network {ms:.0f} ms  |  {len(hands)} hands -> {kept} kept", draw.HAND_LEGEND

    def _detector(self, frame):
        s, res = self.s, self.detector(frame)
        rows = []
        for box, score, cls in zip(res.boxes[::-1], res.scores[::-1], res.classes[::-1]):
            name = self.detector.names.get(int(cls), str(cls))
            cx = (box[0] + box[2]) / 2
            if score >= self.conf:
                color = draw.PALETTE[cls % len(draw.PALETTE)]
                draw.box(frame, box, color, 2 * s)
                draw.badge(frame, f"{name} {score:.2f}", cx, box[1] - 10 * s, color, 0.6 * s)
                rows.insert(0, (name[:14], f"{score:.2f}", color, float(score)))
            elif self.show_rejected:
                draw.box(frame, box, draw.MUTED, 1)
                draw.badge(frame, f"{name} {score:.2f}", cx, box[1] - 8 * s, draw.MUTED, 0.5 * s)
        draw.panel(frame, s, "3  DETECTOR", str(len(rows)), draw.OK, "objects above the threshold", rows[:6])
        self._inset(frame, res.net_input)
        return self._numbers(res, len(rows)), ()

    def _numbers(self, res, kept):
        h, w = res.net_input.shape[:2]
        return f"input {w}x{h}  |  network {res.net_ms:.0f} ms  |  {res.candidates} candidates -> {kept} kept"

    def _inset(self, frame, net_input):
        """Top-right corner: the image exactly as the network receives it."""
        if not self.show_input:
            return
        h, w = net_input.shape[:2]
        tw = frame.shape[1] // 4
        small = cv2.resize(net_input, (tw, tw * h // w))
        x, y = frame.shape[1] - tw - int(14 * self.s), int(46 * self.s)
        frame[y:y + small.shape[0], x:x + tw] = small
        cv2.rectangle(frame, (x, y), (x + tw, y + small.shape[0]), draw.TEXT, 1)
        draw.badge(frame, f"network input {w}x{h}", x + tw / 2, y - 10 * self.s, draw.TEXT, 0.5 * self.s)


def open_source(source, width, height):
    """A camera index ("0") or a path to a video file for rehearsals."""
    if not source.isdigit():
        return cv2.VideoCapture(source)
    cap = cv2.VideoCapture(int(source))
    # USB cameras deliver 30 fps at 720p only as MJPG; the raw format drops to about 10.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def window_closed():
    """True once the window was closed with its own close button."""
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:  # the Qt backend raises instead of answering once the last window is gone
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", default="0", help="camera index or a video file (default: 0)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--pose", default=MODELS / "yolo26n-pose.onnx", help="pose model for mode 1")
    p.add_argument("--detector", default=MODELS / "yolo26n.onnx", help="detector for mode 3")
    p.add_argument("--gestures", default=MODELS / "gesture_recognizer.task", help="gesture model for mode 2")
    p.add_argument("--imgsz", type=int, default=640, help="starting network input, long side (key 7 changes it)")
    p.add_argument("--conf", type=float, default=0.5, help="starting confidence threshold")
    p.add_argument("--level", choices=["shoulder", "nose"], default="shoulder",
                   help="a hand counts as raised when the wrist is above this point")
    p.add_argument("--mirror", action="store_true", help="start mirrored")
    args = p.parse_args()

    cap = open_source(args.source, args.width, args.height)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.source}")
    is_file = not args.source.isdigit()

    demo = Demo(args)
    fullscreen = False
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_file and cap.set(cv2.CAP_PROP_POS_FRAMES, 0) and cap.read()[0]:
                    continue  # a rehearsal video plays in a loop
                break
            cv2.imshow(WINDOW, demo.step(frame))

            k = cv2.waitKey(1) & 0xFF
            if k == 27 or window_closed():
                break
            if k == 13:
                fullscreen = not fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            else:
                demo.key(k)
    except KeyboardInterrupt:
        pass  # Ctrl-C in the terminal is a normal way out
    finally:
        # Stop the helpers first: leaving while a model is mid-run crashes on the way out.
        if demo.gestures:
            demo.gestures.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
