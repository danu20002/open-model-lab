"""MiniGPT: a GPT-style causal Transformer built using PyTorch tensor operations.
No pretrained weights. Byte tokenizer, custom attention, training and generation.
Example: python train_gpt.py --steps 1000
"""
import argparse
import math
import os
from pathlib import Path
import signal
import time
import torch
from torch import nn
import torch.nn.functional as F
from prepare_data import ROOT, prepare, load

SEED = 42
VERSION = 1
stop = False


def stop_after_step(*_):
    # Finish the optimizer update before saving; do not save a half-written step.
    global stop
    stop = True


class CausalAttention(nn.Module):
    def __init__(self, dim, heads, context):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        # Learn weights to project a token embedding into query, key and value.
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.projection = nn.Linear(dim, dim, bias=False)
        # True below/on diagonal means each token may see itself and its past.
        mask = torch.ones(context, context, dtype=torch.bool).tril()
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x):
        batch, length, dim = x.shape
        # Split each projection into independent attention heads: B,H,T,D.
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        # Dot products measure how strongly each query relates to each key.
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        # Prevent access to future target tokens: the core GPT causal constraint.
        scores = scores.masked_fill(~self.causal_mask[:length, :length], float("-inf"))
        # Normalize over keys, then use probabilities to mix value vectors.
        attention = F.softmax(scores, dim=-1)
        out = attention @ v
        out = out.transpose(1, 2).contiguous().view(batch, length, dim)
        return self.projection(out)


class Block(nn.Module):
    def __init__(self, dim, heads, context):
        super().__init__()
        # Pre-normalization stabilizes training; residuals preserve information.
        self.norm1 = nn.LayerNorm(dim)
        self.attention = CausalAttention(dim, heads, context)
        self.norm2 = nn.LayerNorm(dim)
        # Feed-forward network learns nonlinear transformations per token.
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                                 nn.Linear(dim * 4, dim))

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class MiniGPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.context = cfg["context"]
        dim = cfg["dim"]
        # Fixed byte vocabulary 0-255: any UTF-8 text can be encoded losslessly.
        self.token_embedding = nn.Embedding(256, dim)
        self.position_embedding = nn.Embedding(self.context, dim)
        self.blocks = nn.Sequential(*(Block(dim, cfg["heads"], self.context)
                                      for _ in range(cfg["layers"])))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 256, bias=False)
        # Same embedding matrix for input and output reduces parameter count.
        self.head.weight = self.token_embedding.weight
        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids):
        # Token identities plus their positions become vectors.
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.token_embedding(ids) + self.position_embedding(positions)
        x = self.blocks(x)
        # Raw logits predict the next byte at EVERY context position.
        return self.head(self.norm(x))


def batch(tokens, cfg, size, seed, device):
    # Random contiguous windows: each target is its input shifted one byte.
    generator = torch.Generator(device="cpu").manual_seed(seed)
    starts = torch.randint(0, len(tokens) - cfg["context"], (size,), generator=generator)
    indices = starts[:, None] + torch.arange(cfg["context"])[None, :]
    return tokens[indices].long().to(device), tokens[indices + 1].long().to(device)


@torch.no_grad()
def evaluate(model, tokens, cfg, size, device, rounds=8):
    # Fixed validation batches enable meaningful comparisons over time.
    model.eval()
    losses = []
    for i in range(rounds):
        x, y = batch(tokens, cfg, size, 1_000_000 + i, device)
        logits = model(x)
        losses.append(F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1)).item())
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def generate(model, prompt, new_tokens, temperature, device):
    model.eval()
    initial = list(prompt.encode("utf-8")) or [32]
    ids = torch.tensor([initial], dtype=torch.long, device=device)
    for _ in range(new_tokens):
        # The model sees only its last context window.
        logits = model(ids[:, -model.context:])[:, -1, :]
        probs = F.softmax(logits / temperature, dim=-1)
        token = torch.multinomial(probs, 1)
        ids = torch.cat((ids, token), dim=1)
    # Byte-level generations may contain invalid UTF-8 until training improves.
    return bytes(ids[0].tolist()).decode("utf-8", errors="replace")


def atomic_checkpoint(path, state):
    # Save model AND optimizer state; optimizer momentum matters on resume.
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        torch.save(state, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp, path)


def checkpoint_read(path):
    # Load only our own tensor-based checkpoints. Do not unpickle unknown objects.
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["version"] != VERSION:
        raise ValueError("Checkpoint schema mismatch.")
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "gpt-run")
    parser.add_argument("--steps", type=int, default=1000, help="Additional steps, 0 means until stopped.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--refresh-data", action="store_true", help="Build a new snapshot using the reviewed manifest.")
    parser.add_argument("--accept-new-data", action="store_true", help="Continue on a changed snapshot after explicit review.")
    parser.add_argument("--generate", action="store_true", help="Generate from a saved checkpoint; no training.")
    parser.add_argument("--prompt", default="The ")
    parser.add_argument("--tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    args = parser.parse_args()
    if min(args.batch_size, args.context, args.dim, args.heads, args.layers,
           args.threads, args.save_every) <= 0 or args.steps < 0 or args.tokens < 0:
        parser.error("Invalid dimensions, steps, or batch size.")
    if args.dim % args.heads or not 0 < args.lr <= .1 or args.temperature <= 0:
        parser.error("Dimension must be divisible by heads; use positive learning rate and temperature.")
    torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.manual_seed(SEED)
    folder = args.run_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    latest = folder / "latest.pt"
    if args.generate:
        state = checkpoint_read(latest)
        model = MiniGPT(state["config"]).to(device)
        model.load_state_dict(state["model"])
        print(generate(model, args.prompt, args.tokens, args.temperature, device))
        return

    # A lock prevents accidental simultaneous writes to one checkpoint.
    lock = folder / "running.lock"
    try:
        with lock.open("x") as file:
            file.write(str(os.getpid()))
    except FileExistsError:
        raise SystemExit("Run locked. After a crash, verify the trainer has stopped before removing running.lock.")
    try:
        state = checkpoint_read(latest) if latest.exists() else None
        if state is None:
            cfg = {"context": args.context, "dim": args.dim, "heads": args.heads,
                   "layers": args.layers}
            data_id = prepare()
        else:
            cfg = state["config"]  # Resume exactly the architecture originally used.
            data_id = state["dataset_id"]
            if args.refresh_data:
                new_id = prepare()
                if new_id != data_id and not args.accept_new_data:
                    raise ValueError("Dataset changed; review its manifest, then explicitly use --accept-new-data.")
                data_id = new_id
        raw_train, raw_val = load(data_id)
        # Byte tokenization gives 256 possible symbols without fitting a vocabulary.
        train = torch.tensor(list(raw_train), dtype=torch.uint8)
        val = torch.tensor(list(raw_val), dtype=torch.uint8)
        if min(len(train), len(val)) <= cfg["context"]:
            raise ValueError("Training and validation corpora must exceed the context length.")
        model = MiniGPT(cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        step = 0
        if state is not None:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            step = state["step"]
            print(f"Resuming at step {step:,}; previous optimizer settings retained.", flush=True)
        parameter_count = sum(p.numel() for p in model.parameters())
        print(f"{device} | {parameter_count:,} parameters | context {cfg['context']} | {len(train):,}/{len(val):,} train/validation bytes", flush=True)
        print(f"Initial validation loss: {evaluate(model, val, cfg, args.batch_size, device):.4f}", flush=True)
        signal.signal(signal.SIGINT, stop_after_step)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, stop_after_step)
        goal = step + args.steps if args.steps else math.inf
        saved = time.monotonic()

        def save():
            atomic_checkpoint(latest, {"version": VERSION, "config": cfg,
                "dataset_id": data_id, "step": step, "model": model.state_dict(),
                "optimizer": optimizer.state_dict()})
            print(f"Saved step {step:,}", flush=True)

        model.train()
        # Synchronize CUDA for honest training-only throughput (not eval / checkpoint time).
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        window_started = time.perf_counter()
        window_tokens = 0

        def report_metrics():
            nonlocal window_tokens, window_started
            if not window_tokens:
                return
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = max(time.perf_counter() - window_started, 1e-9)
            memory = (f" | CUDA peak allocated {torch.cuda.max_memory_allocated()/1024**2:.1f} MiB"
                      if device == "cuda" else "")
            print(f"Step {step:,} | {window_tokens / elapsed:,.0f} tokens/sec (training){memory}", flush=True)
            window_tokens = 0
            window_started = time.perf_counter()

        while step < goal and not stop:
            x, y = batch(train, cfg, args.batch_size, SEED + step, device)
            logits = model(x)
            # Cross-entropy tells us how wrong the predictions are.
            loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss; previous checkpoint preserved.")
            # Reset old gradients, differentiate through every layer, update weights.
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            window_tokens += x.numel()
            if step % 10 == 0:
                report_metrics()
                print(f"Step {step:,} | train loss {loss.item():.4f}", flush=True)
            if step % args.save_every == 0 or time.monotonic() - saved >= 30:
                report_metrics()
                save()
                saved = time.monotonic()
                print(f"Validation loss: {evaluate(model, val, cfg, args.batch_size, device):.4f}", flush=True)
                if device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                window_started = time.perf_counter()
        report_metrics()
        save()
        print(f"Final validation loss: {evaluate(model, val, cfg, args.batch_size, device):.4f}", flush=True)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
