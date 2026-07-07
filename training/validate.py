import torch
from tqdm import tqdm

from training.metrics import compute_metrics


@torch.no_grad()
def validate_one_epoch(
    model,
    dataloader,
    criterion,
    device,
):
    """
    Validate the model for one epoch.

    Returns:
        Average validation loss,
        Precision,
        Recall,
        F1-score.
    """

    model.eval()

    running_loss = 0.0

    all_logits = []
    all_targets = []

    progress_bar = tqdm(
        dataloader,
        desc="Validation",
        leave=True,
    )

    for batch in progress_bar:

        waveforms = batch["waveforms"].to(device).float()

        targets = batch["targets"].to(device).float()

        logits = model(waveforms)

        loss = criterion(
            logits,
            targets,
        )

        running_loss += loss.item()

        # ------------------------------------
        # Store predictions for whole dataset
        # ------------------------------------

        all_logits.append(
            logits.detach().cpu()
        )

        all_targets.append(
            targets.detach().cpu()
        )

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    # ------------------------------------
    # Average validation loss
    # ------------------------------------

    average_loss = running_loss / len(dataloader)

    # ------------------------------------
    # Compute metrics on entire validation set
    # ------------------------------------

    all_logits = torch.cat(
        all_logits,
        dim=0,
    )

    all_targets = torch.cat(
        all_targets,
        dim=0,
    )

    metrics = compute_metrics(
        all_logits,
        all_targets,
    )

    return (
        average_loss,
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
    )