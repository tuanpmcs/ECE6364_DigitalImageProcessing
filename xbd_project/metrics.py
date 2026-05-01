from __future__ import annotations

import numpy as np

from xbd_project.utils import safe_divide


def confusion_matrix_from_arrays(
    target: np.ndarray,
    prediction: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    target_flat = target.reshape(-1).astype(np.int64)
    prediction_flat = prediction.reshape(-1).astype(np.int64)
    valid = (target_flat >= 0) & (target_flat < num_classes)
    combined = num_classes * target_flat[valid] + prediction_flat[valid]
    counts = np.bincount(combined, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def summarize_confusion_matrix(confusion: np.ndarray) -> dict[str, object]:
    num_classes = confusion.shape[0]
    per_class_iou: list[float] = []
    per_class_f1: list[float] = []
    per_class_precision: list[float] = []
    per_class_recall: list[float] = []
    for class_id in range(num_classes):
        true_positive = float(confusion[class_id, class_id])
        false_positive = float(confusion[:, class_id].sum() - true_positive)
        false_negative = float(confusion[class_id, :].sum() - true_positive)
        union = true_positive + false_positive + false_negative
        precision = safe_divide(true_positive, true_positive + false_positive)
        recall = safe_divide(true_positive, true_positive + false_negative)
        f1 = safe_divide(2.0 * precision * recall, precision + recall)
        iou = safe_divide(true_positive, union)
        per_class_precision.append(precision)
        per_class_recall.append(recall)
        per_class_f1.append(f1)
        per_class_iou.append(iou)
    accuracy = safe_divide(float(np.trace(confusion)), float(confusion.sum()))
    return {
        "accuracy": accuracy,
        "miou": float(np.mean(per_class_iou)),
        "macro_f1": float(np.mean(per_class_f1)),
        "per_class_iou": per_class_iou,
        "per_class_f1": per_class_f1,
        "per_class_precision": per_class_precision,
        "per_class_recall": per_class_recall,
        "confusion_matrix": confusion.astype(int).tolist(),
    }
