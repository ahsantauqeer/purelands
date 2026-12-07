"""Token shards and the data loader (plan Section 4).

Shard file format (.bin):
  - header: 256 int32 values. [0] = MAGIC, [1] = VERSION, [2] = number of tokens. The rest is 0.
  - body:   the tokens as uint16 (GPT-2 ids all fit below 65,536).

The loader reads shards in order with numpy memmap (no need to fit 7 GB in RAM) and hands out
contiguous chunks of B*T+1 tokens: inputs are chunk[:-1], targets are chunk[1:] (next token).
Its whole state is (shard index, position), so a resumed run sees exactly the same data.
At the end of a shard, the leftover tokens (fewer than B*T+1, out of 100M) are skipped.
"""
import glob
import os
import warnings

import numpy as np
import torch

MAGIC = 20261206
VERSION = 1
HEADER_INTS = 256
HEADER_BYTES = HEADER_INTS * 4


def write_shard(path: str, tokens) -> None:
    tokens = np.asarray(tokens)
    if tokens.size and (tokens.min() < 0 or tokens.max() >= 2 ** 16):
        raise ValueError("token ids must fit in uint16")
    header = np.zeros(HEADER_INTS, dtype=np.int32)
    header[0], header[1], header[2] = MAGIC, VERSION, len(tokens)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(header.tobytes())
        f.write(tokens.astype(np.uint16).tobytes())
    os.replace(tmp, path)


def read_header(path: str) -> int:
    header = np.fromfile(path, dtype=np.int32, count=HEADER_INTS)
    if header[0] != MAGIC:
        raise ValueError(f"{path}: not a PureLands shard (bad magic number)")
    if header[1] != VERSION:
        raise ValueError(f"{path}: unsupported shard version {header[1]}")
    ntok = int(header[2])
    expected = HEADER_BYTES + 2 * ntok
    if os.path.getsize(path) != expected:
        raise ValueError(f"{path}: file size doesn't match header (truncated download?)")
    return ntok


def load_shard(path: str) -> np.ndarray:
    ntok = read_header(path)
    return np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_BYTES, shape=(ntok,))


def list_shards(data_dir: str, split: str):
    return sorted(glob.glob(os.path.join(data_dir, f"purelands_{split}_*.bin")))


class ShardedLoader:
    def __init__(self, files, B: int, T: int, device="cpu", wrap_warning: bool = True):
        if isinstance(files, str):
            files = sorted(glob.glob(files))
        if not files:
            raise FileNotFoundError("no shard files found")
        self.files = list(files)
        self.lengths = [read_header(f) for f in self.files]
        self.B, self.T = B, T
        self.device = torch.device(device)
        self.wrap_warning = wrap_warning
        if max(self.lengths) < B * T + 1:
            raise ValueError("every shard is smaller than one micro-batch")
        self.shard_idx, self.pos, self.epoch = 0, 0, 0
        self._tokens, self._loaded = None, None

    def _current(self):
        if self._loaded != self.shard_idx:
            self._tokens = load_shard(self.files[self.shard_idx])
            self._loaded = self.shard_idx
        return self._tokens

    def _next_shard(self):
        self.shard_idx += 1
        self.pos = 0
        if self.shard_idx == len(self.files):
            self.shard_idx = 0
            self.epoch += 1
            if self.wrap_warning:
                warnings.warn("data loader wrapped around: starting another pass over the data")

    def next_batch(self):
        need = self.B * self.T + 1
        while self.pos + need > self.lengths[self.shard_idx]:
            self._next_shard()
        chunk = np.asarray(self._current()[self.pos:self.pos + need]).astype(np.int64)
        self.pos += self.B * self.T
        buf = torch.from_numpy(chunk)
        x = buf[:-1].view(self.B, self.T)
        y = buf[1:].view(self.B, self.T)
        if self.device.type == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        return x, y

    def state_dict(self):
        return {"shard_idx": self.shard_idx, "pos": self.pos, "epoch": self.epoch,
                "files": [os.path.basename(f) for f in self.files]}

    def load_state_dict(self, s):
        if s.get("files") and s["files"] != [os.path.basename(f) for f in self.files]:
            warnings.warn("shard file list differs from the checkpoint's; resuming anyway")
        self.shard_idx, self.pos, self.epoch = s["shard_idx"], s["pos"], s.get("epoch", 0)
