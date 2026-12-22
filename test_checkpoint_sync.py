"""Offline tests: synthetic checkpoint, temporary state, fake HF client."""
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import zipfile
import checkpoint_sync as sync


class TestSync(unittest.TestCase):
    def test_snapshot_and_offline_retry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "latest.pt"
            source.write_bytes(b"dummy checkpoint -- no model")
            train, val = b"training", b"validation"
            h = lambda v: hashlib.sha256(v).hexdigest()
            ident = h((h(train) + h(val)).encode())
            dataset = root / "data" / "snapshots" / ident
            dataset.mkdir(parents=True)
            (dataset / "train.bin").write_bytes(train)
            (dataset / "val.bin").write_bytes(val)
            entry = {"id": "book", "kind": "https-text", "url": "https://example.org/book",
                     "license": "CC0-1.0", "license_url": "https://example.org/license"}
            (root / "sources.json").write_text(json.dumps([entry]), encoding="utf-8")
            (dataset / "manifest.json").write_text(json.dumps({
                "id": ident, "sources": [entry], "train_sha256": h(train), "val_sha256": h(val),
                "train_tokens": len(train), "val_tokens": len(val)}), encoding="utf-8")
            state = {"step": 5, "config": {"dim": 32}, "dataset_id": ident}
            original = sync.snapshot
            with patch.object(sync, "snapshot", side_effect=lambda *a: original(*a, load_checkpoint=lambda _: state)):
                out = root / "backup"
                state_file = out / "state.json"
                calls = []
                sync.run_once(root, source, out, state_file, "owner/model", True, 2000,
                              uploader=lambda *_: (_ for _ in ()).throw(RuntimeError()))
                self.assertEqual(len(list(out.glob("*.zip"))), 1)
                sync.run_once(root, source, out, state_file, "owner/model", True, 2001,
                              uploader=lambda *a: calls.append(a))
                self.assertEqual(calls, [])
                sync.run_once(root, source, out, state_file, "owner/model", True, 4000,
                              uploader=lambda *a: calls.append(a))
                sync.run_once(root, source, out, state_file, "owner/model", True, 6000,
                              uploader=lambda *a: calls.append(a))
                self.assertEqual(len(calls), 1)
                bundle = next(out.glob("*.zip"))
                with zipfile.ZipFile(bundle) as z:
                    self.assertEqual(len(z.namelist()), 5)
                (dataset / "val.bin").write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    original(root, source, out, True, load_checkpoint=lambda _: state)

    def test_private_repo_required(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "test.zip"
            path.write_bytes(b"example")
            called = []
            api = NS(model_info=lambda *a, **kw: NS(private=False, id="owner/model", sha="abc", siblings=[]),
                     upload_file=lambda **kw: called.append(kw))
            with self.assertRaises(ValueError):
                sync.upload(api, "owner/model", path)
            self.assertFalse(called)
            api.model_info = lambda *a, **kw: NS(private=True, id="owner/model", sha="abc", siblings=[])
            sync.upload(api, "owner/model", path)
            self.assertEqual(called[0]["parent_commit"], "abc")
            self.assertEqual(called[0]["repo_type"], "model")


if __name__ == "__main__":
    unittest.main()
