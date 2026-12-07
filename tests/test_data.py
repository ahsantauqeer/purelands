import numpy as np
import pytest
import torch

from data import ShardedLoader, load_shard, read_header, write_shard


def make(tmp_path, sizes):
    files, start = [], 0
    for i, n in enumerate(sizes):
        p = str(tmp_path / f"purelands_train_{i:06d}.bin")
        write_shard(p, np.arange(start, start + n) % 60000)
        files.append(p)
        start += n
    return files


def test_roundtrip(tmp_path):
    p = str(tmp_path / "s.bin")
    toks = np.array([0, 1, 50256, 65535])
    write_shard(p, toks)
    assert read_header(p) == 4
    assert np.array_equal(load_shard(p), toks)


def test_rejects_bad_files(tmp_path):
    p = tmp_path / "bad.bin"
    p.write_bytes(b"\0" * 2000)
    with pytest.raises(ValueError):
        read_header(str(p))
    good = str(tmp_path / "g.bin")
    write_shard(good, np.arange(100))
    with open(good, "ab") as f:
        f.write(b"\0\0")                         # wrong size -> truncated/corrupt
    with pytest.raises(ValueError):
        read_header(good)


def test_inputs_and_targets_shift_by_one(tmp_path):
    files = make(tmp_path, [1000])
    L = ShardedLoader(files, B=2, T=8)
    x, y = L.next_batch()
    assert x.shape == (2, 8)
    assert torch.equal(x.flatten()[1:], y.flatten()[:-1])
    assert x[0, 0] == 0 and y[1, 7] == 16
    x2, _ = L.next_batch()
    assert x2[0, 0] == 16                        # chunks are contiguous, advancing by B*T


def test_shard_boundary(tmp_path):
    files = make(tmp_path, [40, 40])             # B*T+1 = 17: shard 0 gives 2 chunks, then moves on
    L = ShardedLoader(files, B=2, T=8)
    firsts = [L.next_batch()[0][0, 0].item() for _ in range(5)]
    assert firsts == [0, 16, 40, 56, 0]          # leftovers skipped, then wraps to the first shard
    assert L.epoch == 1


def test_resume_position(tmp_path):
    files = make(tmp_path, [100, 100, 100])
    a = ShardedLoader(files, B=1, T=10)
    for _ in range(13):
        a.next_batch()
    state = a.state_dict()
    expected = [a.next_batch()[0] for _ in range(5)]
    b = ShardedLoader(files, B=1, T=10)
    b.load_state_dict(state)
    got = [b.next_batch()[0] for _ in range(5)]
    assert all(torch.equal(e, g) for e, g in zip(expected, got))
