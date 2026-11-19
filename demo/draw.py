"""Drawing, in the look of the knot-detector: dark theme, coloured bones with a
black outline, tips marked with a halo and a crosshair, small dark badges."""
import cv2
import numpy as np


def bgr(hex_color):
    h = hex_color.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


PANEL, ACCENT, OK = bgr("#1a1a2e"), bgr("#e94560"), bgr("#4ecca3")
TEXT, MUTED, BLACK = bgr("#eeeeee"), bgr("#aaaaaa"), (0, 0, 0)
YELLOW, GREEN, CYAN = bgr("#ffdd00"), bgr("#4ade80"), bgr("#22d3ee")
PURPLE, PINK, GREY = bgr("#a78bfa"), bgr("#f472b6"), bgr("#94a3b8")
PALETTE = [PINK, CYAN, YELLOW, GREEN, PURPLE, ACCENT, OK, GREY]
SIDE = {"Left": bgr("#00e5ff"), "Right": bgr("#ff2ecc")}
FONT = cv2.FONT_HERSHEY_SIMPLEX

# A hand: 21 landmarks. Every finger is a chain from the wrist (0) to its tip.
HAND_BONES = {
    YELLOW: [(0, 1), (1, 2), (2, 3), (3, 4)],         # thumb
    GREEN:  [(0, 5), (5, 6), (6, 7), (7, 8)],         # index
    CYAN:   [(0, 9), (9, 10), (10, 11), (11, 12)],    # middle
    PURPLE: [(0, 13), (13, 14), (14, 15), (15, 16)],  # ring
    PINK:   [(0, 17), (17, 18), (18, 19), (19, 20)],  # pinky
}
HAND_PALM = [(5, 9), (9, 13), (13, 17)]
HAND_TIPS = {4, 8, 12, 16, 20}
HAND_LEGEND = [("thumb", YELLOW), ("index", GREEN), ("middle", CYAN), ("ring", PURPLE), ("pinky", PINK), ("palm", GREY)]
BONE_WIDTH = (7, 5, 4, 3)  # thickest at the wrist, thinnest at the tip

# A body: 17 keypoints in COCO order. The wrists are its "tips": they decide the vote.
BODY_BONES = {
    YELLOW: [(0, 1), (0, 2), (1, 3), (2, 4)],         # head
    GREEN:  [(5, 7), (7, 9)],                         # left arm
    CYAN:   [(6, 8), (8, 10)],                        # right arm
    GREY:   [(5, 6), (5, 11), (6, 12), (11, 12)],     # torso
    PURPLE: [(11, 13), (13, 15)],                     # left leg
    PINK:   [(12, 14), (14, 16)],                     # right leg
}
BODY_TIPS = {9, 10}


def _pt(p):
    return int(p[0]), int(p[1])


def bone(img, a, b, color, width):
    width = max(1, round(width))
    cv2.line(img, _pt(a), _pt(b), BLACK, width + 3, cv2.LINE_AA)
    cv2.line(img, _pt(a), _pt(b), color, width, cv2.LINE_AA)


def joint(img, p, color, r):
    r = max(2, round(r))
    cv2.circle(img, _pt(p), r, color, -1, cv2.LINE_AA)
    cv2.circle(img, _pt(p), r, BLACK, 1, cv2.LINE_AA)


def tip(img, p, color, k):
    """A highlighted point: translucent halo, solid dot, crosshair."""
    x, y = _pt(p)
    r = max(4, round(12 * k))
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x - r), max(0, y - r), min(w, x + r + 1), min(h, y + r + 1)
    if x2 > x1 and y2 > y1:
        roi = img[y1:y2, x1:x2]
        over = roi.copy()
        cv2.circle(over, (x - x1, y - y1), r, color, -1, cv2.LINE_AA)
        cv2.addWeighted(over, 0.3, roi, 0.7, 0, roi)
    joint(img, p, color, 7 * k)
    a, b = round(9 * k), round(14 * k)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cv2.line(img, (x + dx * a, y + dy * a), (x + dx * b, y + dy * b), BLACK, 1, cv2.LINE_AA)


def hand(img, pts, k=1.0):
    """pts: [21, 2] pixels. k scales line widths to the size of the hand."""
    for color, bones in HAND_BONES.items():
        for (a, b), width in zip(bones, BONE_WIDTH):
            bone(img, pts[a], pts[b], color, width * k)
    for a, b in HAND_PALM:
        bone(img, pts[a], pts[b], GREY, 6 * k)
    for color, bones in HAND_BONES.items():
        for _, b in bones:
            tip(img, pts[b], color, k) if b in HAND_TIPS else joint(img, pts[b], color, 4 * k)
    joint(img, pts[0], GREY, 6 * k)


def body(img, kpts, k=1.0, min_conf=0.5):
    """kpts: [17, 3] x, y, confidence. Points the model is unsure about are skipped."""
    seen = kpts[:, 2] >= min_conf
    for color, bones in BODY_BONES.items():
        for a, b in bones:
            if seen[a] and seen[b]:
                bone(img, kpts[a], kpts[b], color, 5 * k)
    for color, bones in BODY_BONES.items():
        for _, b in bones:
            if seen[b]:
                tip(img, kpts[b], color, k) if b in BODY_TIPS else joint(img, kpts[b], color, 4 * k)


def ghost(img, pts, paint, alpha=0.35):
    """Paint something faintly: used for what fell below the threshold."""
    h, w = img.shape[:2]
    x1, y1 = np.maximum(pts[:, :2].min(0).astype(int) - 30, 0)
    x2, y2 = np.minimum(pts[:, :2].max(0).astype(int) + 30, (w, h))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    over = roi.copy()
    shifted = pts.copy()
    shifted[:, :2] -= (x1, y1)
    paint(over, shifted)
    cv2.addWeighted(over, alpha, roi, 1 - alpha, 0, roi)


def shade(img, x1, y1, x2, y2, color, alpha):
    """A translucent filled rectangle."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
    if x2 > x1 and y2 > y1:
        roi = img[y1:y2, x1:x2]
        cv2.addWeighted(np.full_like(roi, color), alpha, roi, 1 - alpha, 0, roi)


def _thick(size, bold):
    return max(1, round(size * (2.6 if bold else 1.5)))


def text(img, s, x, y, size, color, bold=False):
    cv2.putText(img, s, (int(x), int(y)), FONT, size, color, _thick(size, bold), cv2.LINE_AA)


def width(s, size, bold=False):
    return cv2.getTextSize(s, FONT, size, _thick(size, bold))[0][0]


def badge(img, s, cx, y, color, size):
    """A dark label with coloured text, centred on cx, its baseline at y."""
    (w, h), base = cv2.getTextSize(s, FONT, size, _thick(size, True))
    x = int(min(max(cx - w / 2, 6), img.shape[1] - w - 6))
    y = int(max(y, h + 8))
    shade(img, x - 6, y - h - 6, x + w + 6, y + base + 3, BLACK, 0.75)
    text(img, s, x, y, size, color, bold=True)


def box(img, b, color, width):
    x1, y1, x2, y2 = map(int, b)
    width = max(1, round(width))
    cv2.rectangle(img, (x1, y1), (x2, y2), BLACK, width + 2, cv2.LINE_AA)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, width, cv2.LINE_AA)


def bar(img, x, y, w, h, value, color, mark=None):
    """A horizontal 0..1 meter; mark draws the threshold on it."""
    x, y, w, h = int(x), int(y), int(w), int(h)
    cv2.rectangle(img, (x, y), (x + w, y + h), bgr("#2a2a3e"), -1)
    cv2.rectangle(img, (x, y), (x + int(w * min(max(value, 0), 1)), y + h), color, -1)
    if mark is not None:
        mx = x + int(w * mark)
        cv2.line(img, (mx, y - 4), (mx, y + h + 4), TEXT, 2)


def panel(img, s, title, big, big_color, caption, rows, meter=None):
    """The card in the top-left corner.

    title: accent line; big + caption: the one number the room should read;
    rows: (label, value, colour or None, 0..1 or None) lines, the last item draws a small meter;
    meter: (value, threshold) for a wide meter under the big number.
    """
    pad, w = 16 * s, 400 * s
    h = pad + 30 * s + 74 * s + 30 * s + (34 * s if meter else 0) + len(rows) * 30 * s + pad / 2
    x, y = 14 * s, 14 * s
    shade(img, x, y, x + w, y + h, PANEL, 0.88)
    cx, cy = x + pad, y + pad + 16 * s
    text(img, title, cx, cy, 0.62 * s, ACCENT, bold=True)
    cy += 74 * s
    text(img, big, cx, cy, 2.2 * s, big_color, bold=True)
    cy += 30 * s
    text(img, caption, cx, cy, 0.6 * s, MUTED)
    if meter:
        cy += 14 * s
        bar(img, cx, cy, w - 2 * pad, 10 * s, meter[0], big_color, meter[1])
        cy += 20 * s
    for label, value, color, frac in rows:
        cy += 30 * s
        text(img, label, cx, cy, 0.6 * s, color or MUTED, bold=color is not None)
        text(img, value, cx + 190 * s, cy, 0.6 * s, TEXT, bold=True)
        if frac is not None:
            bar(img, cx + 262 * s, cy - 11 * s, 104 * s, 9 * s, frac, color or MUTED)


def status(img, s, line, legend=()):
    """The strip along the bottom: numbers on the left, a colour legend on the right."""
    h, w = img.shape[:2]
    shade(img, 0, h - 36 * s, w, h, PANEL, 0.88)
    text(img, line, 14 * s, h - 12 * s, 0.55 * s, MUTED)
    x = w - 14 * s
    for name, color in reversed(legend):
        x -= width(name, 0.5 * s)
        text(img, name, x, h - 12 * s, 0.5 * s, MUTED)
        x -= 26 * s
        cv2.line(img, (int(x), int(h - 17 * s)), (int(x + 18 * s), int(h - 17 * s)), color, max(2, round(3 * s)))
        x -= 14 * s
