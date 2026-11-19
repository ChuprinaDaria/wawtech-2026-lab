"""Hand type with confidence: MediaPipe Gesture Recognizer.

Inside it is the same detect-then-classify idea: find the palm, place 21 hand
landmarks, classify the landmark pattern into a gesture.
"""
import contextlib
import os
import sys
import time
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np


@contextlib.contextmanager
def quiet():
    """MediaPipe reports every model it loads on stderr; keep the terminal clean.

    Its messages come from C++, so the stream itself is parked for a moment.
    A real failure still surfaces: Python exceptions pass straight through.
    """
    sys.stderr.flush()
    saved, null = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(null)
        os.close(saved)


@dataclass
class Hand:
    points: np.ndarray  # [21, 2] landmarks in frame pixels
    name: str           # gesture, "unknown" when none of the known ones fits
    score: float
    side: str           # "Left" or "Right"


class Gestures:
    def __init__(self, path, max_hands=4):
        vision = mp.tasks.vision
        self.last_ms = 0
        with quiet():
            self.recognizer = vision.GestureRecognizer.create_from_options(
                vision.GestureRecognizerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=max_hands,
                    # Low internal thresholds: the demo applies its own, visible one.
                    min_hand_detection_confidence=0.3,
                    min_hand_presence_confidence=0.3,
                    min_tracking_confidence=0.3,
                )
            )
            self(np.zeros((720, 1280, 3), np.uint8))  # the first run loads the rest: do it here, quietly

    def close(self):
        with quiet():  # it reports unloading as well
            self.recognizer.close()

    def __call__(self, frame, mirrored=False):
        """One Hand per hand in the frame, most confident first."""
        h, w = frame.shape[:2]
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        # Video mode wants strictly increasing timestamps.
        self.last_ms = max(self.last_ms + 1, int(time.monotonic() * 1000))
        result = self.recognizer.recognize_for_video(image, self.last_ms)

        hands = []
        for landmarks, gestures, sides in zip(result.hand_landmarks, result.gestures, result.handedness):
            top = gestures[0]
            name = "unknown" if top.category_name in ("", "None") else top.category_name.replace("_", " ").lower()
            # In a mirrored picture a right hand looks like a left one; name the real side.
            side = sides[0].category_name
            if mirrored:
                side = {"Left": "Right", "Right": "Left"}.get(side, side)
            points = np.array([(p.x * w, p.y * h) for p in landmarks], np.float32)
            hands.append(Hand(points, name, top.score, side))
        return sorted(hands, key=lambda hand: -hand.score)
