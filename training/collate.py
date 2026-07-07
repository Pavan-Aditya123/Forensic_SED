import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(batch):
    """
    Collate function for variable-length waveforms.
    """

    waveforms = [
        item["waveform"]
        for item in batch
    ]

    targets = torch.stack(
        [
            item["target"]
            for item in batch
        ]
    )

    filenames = [
        item["filename"]
        for item in batch
    ]

    labels = [
        item["labels"]
        for item in batch
    ]

    waveforms = pad_sequence(
        waveforms,
        batch_first=True,
    )

    return {
        "waveforms": waveforms,
        "targets": targets,
        "filenames": filenames,
        "labels": labels,
    }