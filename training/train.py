import torch
from tqdm import tqdm


def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
):
    """
    Train the model for one epoch.

    Returns:
        Average training loss.
    """

    model.train()

    running_loss = 0.0

    progress_bar = tqdm(
        dataloader,
        desc="Training",
        leave=True,
    )

    for batch in progress_bar:

        waveforms = batch["waveforms"].to(device).float()

        targets = batch["targets"].to(device).float()

        optimizer.zero_grad()

        logits = model(waveforms)

        loss = criterion(
            logits,
            targets,
        )

        loss.backward()

        optimizer.step()

        running_loss += loss.detach().item()

        # Update progress bar
        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}"
        )

    average_loss = running_loss / len(dataloader)

    return average_loss