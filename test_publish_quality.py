"""Mock server tests; no real account, token or network operations."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from publish_quality import publish


class TestPublish(unittest.TestCase):
    def test_private_hash_and_compare_and_swap(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = {"context": 128, "dim": 96, "heads": 4, "layers": 3}
            recipe = {"protocol":1,"seed":1000000,"rounds":16,"batch_size":1,
                      "threads":1,"tokenizer":"byte-256","torch":"2.10.0+cpu"}
            dataset = "a"*64
            group = hashlib.sha256(json.dumps({"dataset_id":dataset,"config":cfg,
                "recipe":recipe},sort_keys=True).encode()).hexdigest()
            folder = root / ".lab" / "quality" / group
            folder.mkdir(parents=True)
            backups = root / ".lab" / "checkpoint-backups"
            backups.mkdir()
            name = "b"*64 + "-portable.zip"
            bundle = backups / name
            bundle.write_bytes(b"fake archive bytes")
            zhash = hashlib.sha256(bundle.read_bytes()).hexdigest()
            loss = 2.0
            record = {"group":group,"dataset_id":dataset,"config":cfg,"step":2,
                      "checkpoint_sha256":"b"*64,"bundle":name,"bundle_sha256":zhash,
                      "recipe":recipe,"validation_tokens":2048,"validation_loss":loss,
                      "perplexity":math.exp(loss),"accuracy":0.3}
            for kind in ("latest","best"):
                (folder / (kind+".json")).write_text(json.dumps(record))
            commits=[]
            files=[NS(rfilename="checkpoints/"+name,size=bundle.stat().st_size,lfs=NS(sha256=zhash))]
            info=NS(private=False,id="owner/model",sha="c"*40,siblings=files)
            prior_file = root / "remote.json"
            api=NS(model_info=lambda *a,**kw:info, create_commit=lambda **kw:commits.append(kw),
                   hf_hub_download=lambda *a,**kw:str(prior_file))
            with self.assertRaises(ValueError):
                publish(api,"owner/model",root,NS)
            info.private=True
            files[0].lfs.sha256="d"*64
            self.assertEqual(publish(api,"owner/model",root,NS),0)
            files[0].lfs.sha256=zhash
            self.assertEqual(publish(api,"owner/model",root,NS),2)
            self.assertEqual(commits[-1]["parent_commit"],"c"*40)
            prior_file.write_text(json.dumps({**record,"step":3,"validation_loss":3.0,"perplexity":math.exp(3)}))
            for kind in ("latest","best"):
                files.append(NS(rfilename=f"quality/{group}/{kind}.json",size=prior_file.stat().st_size))
            self.assertEqual(publish(api,"owner/model",root,NS),1)
            self.assertTrue(commits[-1]["operations"][0].path_in_repo.endswith("/best.json"))
            prior_file.write_text(json.dumps(record))
            self.assertEqual(publish(api,"owner/model",root,NS),0)


if __name__ == "__main__":
    unittest.main()
