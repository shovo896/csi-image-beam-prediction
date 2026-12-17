"""Beam-selection metrics and two-group performance attribution."""
from dataclasses import dataclass


def count_topk(logits, labels, k: int) -> int:
    if not 1 <= k <= logits.shape[1]:
        raise ValueError("k must be between 1 and the number of classes")
    return int(logits.topk(k, dim=1).indices.eq(labels[:, None]).any(dim=1).sum().item())


@dataclass(frozen=True)
class Attribution:
    baseline: float
    image: float
    synthetic: float
    joint: float


def group_shapley(image_accuracy: float, synthetic_accuracy: float,
                  joint_accuracy: float, classes: int = 32) -> Attribution:
    """Inputs in percent; outputs in percentage points above random chance.

    Coalition scores come from separately trained models, not per-sample SHAP
    explanations or causal sensor effects.
    """
    if classes < 2 or not all(0 <= x <= 100 for x in
                              (image_accuracy, synthetic_accuracy, joint_accuracy)):
        raise ValueError("Expected percent accuracies in [0,100] and at least two classes")
    baseline = 100 / classes
    image = ((image_accuracy - baseline) + (joint_accuracy - synthetic_accuracy)) / 2
    synthetic = ((synthetic_accuracy - baseline) + (joint_accuracy - image_accuracy)) / 2
    return Attribution(baseline, image, synthetic, joint_accuracy)
