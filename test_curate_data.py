"""Offline staging tests: synthetic books, no live corpus or network."""
import json
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError
from curate_data import build, urls, approved_catalog, fetch


def entry(i, author):
    return {"id":i,"title":f"Title {i}","author":author,"death_year":1900,
            "language":"en","license":"public-domain","reviewed":True,
            "source_url":f"https://www.gutenberg.org/ebooks/{i}"}


def body(text):
    return ("*** START OF THE PROJECT GUTENBERG EBOOK test ***\n"+text*400+
            "\n*** END OF THE PROJECT GUTENBERG EBOOK test ***").encode()


class CurateTests(unittest.TestCase):
    def test_staging_cache_dedup_group_split(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            catalog=root/"catalog.json"
            catalog.write_text(json.dumps([entry(11,"Author A"),entry(12,"Author A"),entry(13,"Author B"),
                                           entry(14,"Author C"),entry(15,"Author D")]))
            raw={11:body("alpha "),12:body("beta "),13:body("gamma "),14:body("gamma "),15:body("delta ")}
            calls=[]
            def mock(url):
                calls.append(url)
                i=int(url.split("/")[-2])
                return raw[i]
            first=build(root,catalog,5,downloader=mock)
            self.assertEqual(len(calls),5)
            self.assertEqual(first["train_documents"]+first["validation_documents"],4)
            snap=root/first["candidate"]
            m=json.loads((snap/"manifest.json").read_text())
            train={r["author"] for r in m["sources"] if r["split"]=="train"}
            val={r["author"] for r in m["sources"] if r["split"]=="validation"}
            self.assertFalse(train&val)
            self.assertFalse((root/"data"/"snapshots").exists())
            second=build(root,catalog,5,offline=True,downloader=lambda _:self.fail("network"))
            self.assertEqual(first["dataset_id"],second["dataset_id"])
            self.assertEqual(len(calls),5)
            self.assertEqual(urls(1234)[0],"https://gutenberg.pglaf.org/1/2/3/1234/1234-0.txt")
            with self.assertRaises(ValueError):
                fetch("https://www.gutenberg.org/ebooks/11")

    def test_missing_book_cooldown_and_no_repeat_requests(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            catalog=root/"catalog.json"
            catalog.write_text(json.dumps([entry(21,"Author A"),entry(22,"Author B"),entry(23,"Author C")]))
            calls=[]
            def mock(url):
                calls.append(url)
                i=int(url.split("/")[-2])
                if i==23:
                    raise HTTPError(url,404,"missing",None,None)
                return body("alpha " if i==21 else "beta ")
            result=build(root,catalog,3,downloader=mock)
            self.assertEqual(len(calls),4)
            self.assertEqual(result["network_book_attempts"],3)
            second=build(root,catalog,3,downloader=lambda _:self.fail("repeated network"))
            self.assertEqual(second["dataset_id"],result["dataset_id"])
            self.assertEqual(second["network_book_attempts"],0)

    def test_unreviewed_catalog_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"catalog.json"
            path.write_text(json.dumps([{**entry(11,"Author"),"reviewed":False}]))
            with self.assertRaises(ValueError):
                approved_catalog(path)


if __name__=="__main__":
    unittest.main()
