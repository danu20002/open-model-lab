"""Tiny local synthetic checkpoint fixture; no live training or network."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import torch
import model_quality as quality
from train_gpt import MiniGPT, VERSION
from checkpoint_sync import snapshot


class TestQuality(unittest.TestCase):
    def test_deterministic_and_atomic_groups(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            backup = root / ".lab" / "checkpoint-backups"
            out = root / ".lab" / "quality"
            out.mkdir(parents=True)
            train, val = b"training string " * 20, b"validation string " * 20
            h = lambda b: hashlib.sha256(b).hexdigest()
            ident = h((h(train) + h(val)).encode())
            dataset = root / "data" / "snapshots" / ident
            dataset.mkdir(parents=True)
            (dataset / "train.bin").write_bytes(train)
            (dataset / "val.bin").write_bytes(val)
            (dataset / "manifest.json").write_text(json.dumps({
                "id": ident, "train_sha256": h(train), "val_sha256": h(val),
                "train_tokens": len(train), "val_tokens": len(val), "sources": []
            }))
            (root / "sources.json").write_text("[]")
            cfg = {"dim": 16, "context": 8, "heads": 2, "layers": 1}
            model = MiniGPT(cfg)
            source = root / "latest.pt"
            torch.save({"version": VERSION, "step": 5, "config": cfg, "dataset_id": ident,
                        "model": model.state_dict()}, source)
            bundle, _ = snapshot(root, source, backup, True)
            a = quality.measure(root, bundle)
            b = quality.measure(root, bundle)
            self.assertEqual(a, b)
            self.assertEqual(a["validation_tokens"], 16*8)
            self.assertEqual(quality.promote(out, a), (True, True))
            old = {**a, "step": 4, "validation_loss": a["validation_loss"] - 0.05}
            self.assertEqual(quality.promote(out, old), (False, True))
            self.assertEqual(json.loads((out / a["group"] / "latest.json").read_text())["step"], 5)
            self.assertEqual(json.loads((out / a["group"] / "best.json").read_text())["step"], 4)
            same = {**a, "bundle_sha256": "a"*64, "validation_loss": a["validation_loss"] - 0.10}
            self.assertEqual(quality.promote(out, same), (False, True))
            self.assertEqual(json.loads((out / a["group"] / "latest.json").read_text())["bundle_sha256"], a["bundle_sha256"])
            self.assertEqual(json.loads((out / a["group"] / "best.json").read_text())["bundle_sha256"], "a"*64)
            newer = {**a, "step": 6, "validation_loss": a["validation_loss"] + 1}
            self.assertEqual(quality.promote(out, newer), (True, False))
            better = {**a, "step": 7, "validation_loss": a["validation_loss"] - 0.15}
            self.assertEqual(quality.promote(out, better), (True, True))
            self.assertEqual(json.loads((out / a["group"] / "latest.json").read_text())["step"], 7)
            self.assertEqual(json.loads((out / a["group"] / "best.json").read_text())["step"], 7)
            with self.assertRaises(ValueError):
                quality.promote(out, {**a, "config": {**cfg, "heads": 1}})
            (dataset / "val.bin").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                quality.measure(root, bundle)


if __name__ == "__main__":
    unittest.main()
