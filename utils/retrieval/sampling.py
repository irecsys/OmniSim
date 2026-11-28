"""Sample catalogue items uniformly without replacement for guest-user simulation.

The sample contains at most the number of available rows. Each returned mapping
contains the stored item fields and its normalized embedding. A supplied seed makes
the sample reproducible; None requests a fresh random stream."""
import numpy as np


def sample_items(backend, size, seed=None):
    """Return up to size catalogue records sampled without replacement.

    Args:
        backend: Open LocalBackend providing records and normalized vectors.
        size: Requested sample size, capped by the catalogue size.
        seed: Optional NumPy random seed for reproducibility.

    Returns:
        Item mappings with an additional embedding field."""
    n = min(int(size), backend.n)
    rows = np.random.default_rng(seed).permutation(backend.n)[:n]
    return [dict(backend.items[r], embedding=backend.item_embedding(r)) for r in rows.tolist()]
