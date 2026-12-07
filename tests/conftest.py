import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data import write_shard  # noqa: E402


@pytest.fixture
def tiny_data(tmp_path):
    """Synthetic shards for the 'tiny' preset (vocab 512): 2 train shards + 1 val shard."""
    rng = np.random.default_rng(0)

    def learnable(n):
        # next token = previous + 7 (mod 512), with a random jump every 32 tokens: a model can learn this
        x = np.empty(n, dtype=np.int64)
        x[0] = 0
        for i in range(1, n):
            x[i] = rng.integers(0, 512) if i % 32 == 0 else (x[i - 1] + 7) % 512
        return x

    d = tmp_path / "data"
    d.mkdir()
    write_shard(str(d / "purelands_train_000000.bin"), learnable(3000))
    write_shard(str(d / "purelands_train_000001.bin"), learnable(3000))
    write_shard(str(d / "purelands_val_000000.bin"), learnable(2000))
    return str(d)
