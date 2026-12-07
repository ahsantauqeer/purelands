"""PureLands configuration.

Two dataclasses:
  - ModelConfig: the shape of the network (plan Section 2).
  - TrainConfig: everything about how we train it (plan Section 3).

Presets:
  - "full"  : the real ~201M model for the RunPod H100 run.
  - "proxy" : ~73M model (8 layers x 640) for the learning-rate sweep on Kaggle.
  - "debug" : ~10M model for a few-minute sanity run on Kaggle.
  - "tiny"  : a toy model used only by the unit tests (runs on a laptop CPU).
"""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    n_layer: int = 16
    d_model: int = 896          # 7 x 128, friendly to tensor cores
    n_head: int = 14            # head size 64
    d_mlp: int = 2432           # SwiGLU hidden size, ~2/3 * 4 * 896 rounded up to x128
    vocab_size: int = 50304     # GPT-2's 50,257 padded up to a multiple of 128
    block_size: int = 1024      # context length
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    logit_softcap: float = 30.0
    init_std: float = 0.02
    # Std of the shared embedding/output matrix. The plan says 0.02 (same as everything else).
    # Note: with tied weights + zero-init blocks, 0.02 gives an initial loss of ~16, not ln(V)~10.83,
    # because the model starts out predicting "the next token equals this one". ~0.001 gives ~10.83.
    embed_init_std: float = 0.02

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


_MODEL_PRESETS = {
    "full": dict(),
    "proxy": dict(n_layer=8, d_model=640, n_head=10, d_mlp=1792),
    "debug": dict(n_layer=4, d_model=192, n_head=3, d_mlp=512),
    "tiny": dict(n_layer=2, d_model=64, n_head=2, d_mlp=192, vocab_size=512, block_size=64),
}


def model_config(preset: str) -> ModelConfig:
    return ModelConfig(**_MODEL_PRESETS[preset])


@dataclass
class TrainConfig:
    preset: str = "full"
    run_name: str = ""

    # --- batch (Section 3.2) ---
    batch_tokens: int = 524_288     # 512 sequences x 1024 tokens per optimizer step
    micro_batch: int = 0            # 0 = find the largest power of two that fits (GPU only)

    # --- optimizers (Section 3.1). Updated after the Phase 3 sweep. ---
    # From the Kaggle LR sweep 2026-12-07 (proxy 8x640, 200M tokens): best val loss 3.8221 at
    # Muon 0.01 / AdamW 6e-3 (vs 3.8638 at the plan default 0.02 / 3e-3). See runs/kaggle_sweep.
    muon_lr: float = 0.01
    adam_lr: float = 6e-3
    muon_momentum: float = 0.95
    ns_steps: int = 5
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8
    grad_clip: float = 1.0

    # --- LR schedule: warmup-stable-decay (Section 3.3) ---
    warmup_steps: int = 100
    decay_frac: float = 0.2
    max_tokens: int = 0             # >0: fixed token target T. 0: budget controller picks T.

    # --- budget controller (Section 3.4) ---
    price_per_hour: float = 0.0
    train_budget_usd: float = 7.5
    budget_safety: float = 0.97
    min_tokens_per_sec: float = 200_000
    measure_start: int = 20         # throughput is measured between these steps
    measure_end: int = 50
    recheck_every: int = 100
    hard_stop_frac: float = 1.05

    # --- logging and eval (Section 3.5) ---
    log_every: int = 10
    val_every: int = 250
    val_tokens: int = 5_000_000
    sample_every: int = 1000
    sample_prompt: str = "The most important thing to understand about the human body is"

    # --- checkpoints (Section 3.6) ---
    ckpt_every_minutes: float = 30.0
    keep_ckpts: int = 2
    upload: bool = False
    hf_ckpt_repo: str = ""          # "" -> <your-hf-user>/purelands-200m-base (or -<preset>)

    # --- loss-spike watchdog (Section 3.6) ---
    snapshot_every: int = 200
    spike_factor: float = 1.5
    spike_patience: int = 3
    max_rollbacks: int = 3
    ema_beta: float = 0.95

    # --- system ---
    compile: bool = True
    seed: int = 1337
    data_dir: str = "data"
    out_dir: str = "runs"
    wandb: bool = False


_TRAIN_PRESETS = {
    "full": dict(),
    # LR sweep: ~250M tokens per run, same global batch as the main run so LRs transfer.
    "proxy": dict(max_tokens=250_000_000, val_every=100, sample_every=250),
    # A few minutes on a T4: loss should fall and samples start to look like words.
    "debug": dict(batch_tokens=65_536, max_tokens=20_000_000, warmup_steps=30,
                  val_every=50, val_tokens=1_000_000, sample_every=100),
    # Unit tests only.
    "tiny": dict(batch_tokens=256, micro_batch=2, max_tokens=256 * 50, warmup_steps=2,
                 val_every=0, val_tokens=1024, sample_every=0, log_every=1,
                 compile=False, snapshot_every=1000),
}


def train_config(preset: str, **overrides) -> TrainConfig:
    kw = dict(_TRAIN_PRESETS[preset])
    kw.update(overrides)
    return TrainConfig(preset=preset, **kw)
