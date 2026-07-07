import torch


def compute_metrics(
    logits,
    targets,
    threshold=0.5,
):
    """
    Computes Precision, Recall and F1-score
    for multi-label classification.
    """

    predictions = (torch.sigmoid(logits) >= threshold).float()

    targets = targets.float()

    tp = (predictions * targets).sum()

    fp = (predictions * (1 - targets)).sum()

    fn = ((1 - predictions) * targets).sum()

    precision = tp / (tp + fp + 1e-8)

    recall = tp / (tp + fn + 1e-8)

    f1 = (
        2
        * precision
        * recall
        / (precision + recall + 1e-8)
    )

    return {
        "precision": precision.item(),
        "recall": recall.item(),
        "f1": f1.item(),
    }