import random
import numpy as np
import torch
from torch.utils.data import Dataset


class LetterboxSquareResize:
    """Aspect-preserving resize to max_side=size followed by centered black padding to (size, size)."""

    def __init__(self, size: int) -> None:
        self.size = int(size)

    def __call__(self, img):
        from PIL import Image

        w, h = img.size
        if w == self.size and h == self.size:
            return img
        scale = self.size / float(max(w, h))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resampling = getattr(Image, "Resampling", Image).BICUBIC
        resized = img.resize((new_w, new_h), resampling)
        if new_w == self.size and new_h == self.size:
            return resized
        canvas = Image.new("RGB", (self.size, self.size), (0, 0, 0))
        offset = ((self.size - new_w) // 2, (self.size - new_h) // 2)
        canvas.paste(resized, offset)
        return canvas

def calculate_positive_weights(targets: np.ndarray) -> torch.Tensor:
    """
    Calculates positive weights for BCEWithLogitsLoss to handle multilabel class imbalance.
    """
    positives = targets.sum(axis=0).astype(np.float32)
    total_samples = targets.shape[0]
    negatives = total_samples - positives

    weights = np.divide(negatives, np.maximum(positives, 1.0), dtype=np.float32)
    weights[~np.isfinite(weights)] = 1.0
    weights[positives == 0] = 1.0
    
    # Dampen the weights using square root to prevent extreme clumping of probabilities
    weights = np.sqrt(weights)

    return torch.tensor(weights, dtype=torch.float32)


def worker_init_fn(worker_id: int) -> None:
    """Ensures diverse random seeding across DataLoader workers."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    seed: int,
    prefetch_factor: int = 2,
    is_graph: bool = False
):
    """
    A standardized DataLoader constructor. When is_graph=True, attaches the dataset's
    dense collate_fn if defined.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)

    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": False,
        "worker_init_fn": worker_init_fn,
        "generator": generator,
    }

    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = prefetch_factor if prefetch_factor is not None else 2

    if is_graph:
        collate_fn = getattr(dataset, "collate_fn", None)
        if collate_fn is not None:
            kwargs["collate_fn"] = collate_fn

    from torch.utils.data import DataLoader
    return DataLoader(**kwargs)