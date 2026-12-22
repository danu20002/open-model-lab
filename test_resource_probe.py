"""Tests for bounded resource metrics and conservative planning."""
import unittest
from resource_probe import cpu_percent, parse_nvidia, recommendation, probe, GIB


class ResourceTests(unittest.TestCase):
    def test_cpu_delta_and_invalid(self):
        self.assertEqual(cpu_percent((100,30),(200,70)),60.0)
        self.assertIsNone(cpu_percent((100,30),(100,30)))
        self.assertIsNone(cpu_percent(None,(100,30)))
        self.assertIsNone(cpu_percent((100,30),(110,50)))

    def test_nvidia(self):
        result=parse_nvidia("54, 2048, 8192\n12, 512, 4096")
        self.assertEqual(result["devices"][0]["vram_total_mib"],8192)
        self.assertIsNone(parse_nvidia("N/A, 512, 4096"))
        self.assertIsNone(parse_nvidia("30, 9000, 8192"))

    def test_probe_conservative(self):
        samples=iter([(100,40),(200,105)])
        result=probe(sampler=lambda:next(samples),memory=lambda:{"total_bytes":16*GIB,"available_bytes":2*GIB},
                     gpu=lambda:{"status":"unknown"},sleep=lambda _:None)
        self.assertEqual(result["cpu"]["utilization_percent"],35)
        self.assertEqual(result["recommendation"]["recommended_extra_cpu_threads"],0)
        self.assertEqual(result["recommendation"]["status"],"memory_constrained")
        self.assertEqual(recommendation(40,{"available_bytes":5*GIB},{},8)["recommended_extra_cpu_threads"],2)
        self.assertEqual(recommendation(None,None,{},8)["status"],"insufficient_telemetry")
        self.assertEqual(recommendation(80,{"available_bytes":5*GIB},{},8)["status"],"cpu_constrained")


if __name__=="__main__":
    unittest.main()
