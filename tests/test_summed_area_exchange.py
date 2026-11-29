from pathlib import Path
import json
import unittest

import numpy as np


class ExchangeTests(unittest.TestCase):
    def test_exchange_bundle(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        for version in bundle["versions"][:2]:
            self.assertIn("north", version["available"])
        self.assertNotIn("mid", bundle["versions"][0]["available"])
        self.assertIn("mid", bundle["versions"][1]["available"])
        cut = bundle["calibration"][0]["box"][2]
        self.assertTrue(any(lo < cut < hi for _, (lo, hi), _ in
                            [(x["id"], x["rows"], x["seed"]) for x in bundle["strips"]]))
        self.assertTrue(any(w["box"][0] < cut < w["box"][2] for w in bundle["windows"]))
        for x in bundle["strips"]:
            samples = np.random.default_rng(x["seed"]).integers(-2, 3, size=(7, 3))
            self.assertTrue(np.ptp(samples) > 0)

    def test_exchange_relationships(self):
        path = Path(__file__).resolve().parents[1] / "inputs" / "exchange.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        partitions = bundle["strips"]
        mark = bundle["calibration"][0]["box"][2]
        window = next(w for w in bundle["windows"] if w["id"] == "dark-edge")
        self.assertTrue(window["box"][0] < mark < window["box"][2])
        self.assertTrue(partitions[1]["rows"][0] < mark < partitions[1]["rows"][1])
        old, new = bundle["requests"]
        self.assertEqual(old["windows"][1], new["windows"][1])
        self.assertNotEqual(old["version"], new["version"])
        self.assertEqual(bundle["limits"]["source_reads"][2], 0)
