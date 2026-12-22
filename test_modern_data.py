import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import modern_data as m

class ModernTests(unittest.TestCase):
    def test_mbpp_splits(self):
        for task, want in [(1, None), (10, None), (11, "test"), (510,"test"), (511,"validation"), (600,"validation"), (601,"train"), (974,"train")]:
            row = m.record("mbpp", "official", {"task_id":task, "text":"Write a function", "code":"def f():\n    return 1"})
            self.assertEqual(row[0] if row else None, want)
    def test_dolly_grouping(self):
        a = {"instruction":"Example", "context":"Some data", "response":"One"}
        b = dict(a, response="Two")
        self.assertEqual(m.record("dolly","all",a)[:2],m.record("dolly","all",b)[:2])
    def test_sensitive(self):
        self.assertIsNone(m.record("gsm8k", "train", {"question":"a@example.com","answer":"text"}))
    def test_url(self):
        for bad in ("http://huggingface.co/data", "https://example.org/data","https://user@huggingface.co/data"):
            with self.assertRaises(ValueError):
                m.check_url(bad)
    def test_atomic_dedupe_and_cache(self):
        cfg = json.loads((m.ROOT/"modern_sources.json").read_text("utf-8-sig"))["gsm8k"]
        train = b'{"question":"duplicate","answer":"old"}\n{"question":"learn","answer":"safe"}\n'
        test = b'{"question":" DUPLICATE ","answer":"held out"}\n'
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with patch.object(m,"fetch", side_effect=lambda u:train if u.endswith("train.jsonl") else test):
                out, manifest = m.stage("gsm8k",cfg,root)
            self.assertEqual(manifest["counts"],{"train":1,"test":1})
            self.assertNotIn("duplicate",(out/"train.txt").read_text())
            self.assertEqual(m.stage("gsm8k",cfg,root,True)[0],out)
            cache = root/"cache"/"gsm8k"/cfg["revision"]/"train.jsonl"
            cache.write_bytes(b"changed")
            with self.assertRaises(ValueError): m.stage("gsm8k",cfg,root,True)
if __name__ == "__main__": unittest.main()

