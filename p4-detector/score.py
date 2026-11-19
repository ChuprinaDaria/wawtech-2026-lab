"""Compare predicted boxes with the labelled ones: who found whom."""
import numpy as np


def iou(a, b):
    """Boxes [n, 4] and [m, 4] as x1 y1 x2 y2 -> [n, m] intersection over union."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(pred, scores, truth, threshold=0.5):
    """Give every prediction, best first, the free labelled box it overlaps most.

    Returns (hit, found): hit[i] is True when prediction i is a true detection, found[j] when label j was found."""
    hit, found = np.zeros(len(pred), bool), np.zeros(len(truth), bool)
    if not len(pred) or not len(truth):
        return hit, found
    overlap = iou(pred, truth)
    for i in np.argsort(scores)[::-1]:
        overlap[i, found] = 0
        j = overlap[i].argmax()
        if overlap[i, j] >= threshold:
            hit[i], found[j] = True, True
    return hit, found


def prf(tp, fp, fn):
    """Precision, recall and F1 from the three counts."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def average_precision(scores, hit, n_truth):
    """Area under the precision-recall curve: one number that does not depend on the threshold you picked."""
    if not n_truth or not len(scores):
        return 0.0
    order = np.argsort(scores)[::-1]
    tp = np.cumsum(np.asarray(hit)[order])
    fp = np.cumsum(~np.asarray(hit)[order])
    recall = np.concatenate([[0], tp / n_truth, [tp[-1] / n_truth]])
    precision = np.concatenate([[1], tp / (tp + fp), [0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]  # the curve never goes back up
    return float(np.sum(np.diff(recall) * precision[1:]))
