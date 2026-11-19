"""The rule that turns body keypoints into a vote.

Keypoints come in COCO order (17 points per person): each is x, y, confidence.
Image y grows downwards, so "above" means a smaller y.
"""
NOSE, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 0, 5, 6, 9, 10


def hand_raised(kpts, level="shoulder", min_conf=0.5):
    """True if at least one wrist is above the reference point.

    level="shoulder": the wrist is above the shoulder of the same arm.
    level="nose":     stricter, ignores a chin resting on a hand or a phone held up.
    """
    for shoulder, wrist in ((L_SHOULDER, L_WRIST), (R_SHOULDER, R_WRIST)):
        ref = NOSE if level == "nose" else shoulder
        if kpts[wrist, 2] >= min_conf and kpts[ref, 2] >= min_conf and kpts[wrist, 1] < kpts[ref, 1]:
            return True
    return False
