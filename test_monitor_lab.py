"""Offline monitor tests: synthetic locks and disk status, no live process control."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
import monitor_lab as monitor


class MonitorTests(unittest.TestCase):
    def test_stale_and_lag(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            now=100000
            def make(rel,content,mtime):
                p=root/rel
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(content)
                os.utime(p,(mtime,mtime))
            make("gpt-run/running.lock","10",now-10000)
            make("gpt-run/latest.pt","no tensor load",now-100)
            make(".lab/checkpoint-backups/sync.lock","11",now-10000)
            make(".lab/checkpoint-backups/test-portable.zip","backup",now-10000)
            make(".lab/checkpoint-backups/state.json",json.dumps({"last_sample":now-10000}),now-10000)
            make(".lab/quality/quality.lock","12",now-10000)
            make(".lab/quality/state.json",json.dumps({"last_poll":now-10000,"checked":[]}),now-10000)
            make("data/candidates/curate.lock","13",now-10000)
            state=monitor.health(root,now,lambda pid:"dead" if pid==13 else "alive",
                                lambda _:NS(total=100*monitor.MIN_GIB,free=100))
            self.assertEqual(state["status"],"attention")
            self.assertIn("backup:checkpoint_backup_lag",state["issues"])
            self.assertIn("quality:newest_portable_not_evaluated",state["issues"])
            self.assertIn("curator:stale_lock",state["issues"])
            self.assertIn("disk:low_space",state["issues"])
            self.assertNotIn("trainer:checkpoint_not_fresh",state["issues"])
            monitor.persist(root,state)
            monitor.persist(root,{**state,"checked_at":now+60})
            events=json.loads((root/".lab"/"health"/"events.json").read_text())["events"]
            self.assertEqual(len(events),1)
            self.assertEqual(json.loads((root/".lab"/"health"/"latest.json").read_text())["checked_at"],now+60)

    def test_starting_or_offline_not_healthy(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            state=monitor.health(root,disk_usage=lambda _:NS(total=100*monitor.MIN_GIB,free=10*monitor.MIN_GIB))
            self.assertEqual(state["status"],"offline_or_unknown")
            self.assertEqual(state["backup"]["quota"]["status"],"unknown")
            p=root/".lab"/"checkpoint-backups"/"sync.lock"
            p.parent.mkdir(parents=True)
            p.write_text("12")
            now=p.stat().st_mtime+100
            state=monitor.health(root,now,lambda _: "alive",
                                lambda _:NS(total=100*monitor.MIN_GIB,free=10*monitor.MIN_GIB))
            self.assertEqual(state["status"],"observed_only")
            self.assertNotIn("backup:no_recent_sample",state["issues"])

    def test_actual_own_pid_query_only(self):
        self.assertEqual(monitor.pid_status(os.getpid()),"alive")
        self.assertEqual(monitor.pid_status(-1),"unknown")


if __name__=="__main__":
    unittest.main()
