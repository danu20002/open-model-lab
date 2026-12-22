"""Check that future tokens cannot affect earlier predictions."""
import torch
from train_gpt import MiniGPT
torch.set_num_threads(2)
torch.manual_seed(42)
model = MiniGPT({"context": 16, "dim": 32, "heads": 4, "layers": 2})
model.eval()
first = torch.tensor([[1, 2, 3, 4, 5, 6]])
second = torch.tensor([[1, 2, 3, 40, 50, 60]])
with torch.no_grad():
    a = model(first)
    b = model(second)
assert a.shape == (1, 6, 256)
assert torch.allclose(a[:, :3], b[:, :3], atol=1e-6), "future token leakage"
assert not torch.allclose(a[:, 3:], b[:, 3:]), "model ignores suffix"
print("PASS: output shape and causal masking verified.")

# Fixed benchmark model: verify parameter count and causal masking without CUDA.
from orchestrate import BENCHMARK_FLAGS
cfg = {key[2:]: int(value) for key, value in zip(BENCHMARK_FLAGS[::2], BENCHMARK_FLAGS[1::2]) if key != "--batch-size"}
benchmark = MiniGPT(cfg).eval()
count = sum(p.numel() for p in benchmark.parameters())
assert 4_500_000 <= count <= 5_500_000
with torch.no_grad():
    a, b = benchmark(first), benchmark(second)
assert torch.allclose(a[:, :3], b[:, :3], atol=1e-5)
assert a.shape == (1, 6, 256)
print(f"PASS: benchmark preset has {count:,} parameters and causal masking.")
