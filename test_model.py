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
