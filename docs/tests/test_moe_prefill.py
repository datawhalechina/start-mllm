"""复核六次图文预填充、离线实验台和入门练习的数据。"""

import hashlib
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from projects.moe_serving import prefill as lab
from projects.moe_serving.replay import load_trace


class PrefillTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = lab.load()

    def test_reconstruct_prompt(self):
        for case in lab.CASES:
            request = [r for r in self.rows if r["case"] == case]
            self.assertEqual(len(request), 160)
            self.assertEqual(lab.stats(request)["route_count"], 347 * 8 * 40)
            self.assertEqual([r["tokens"] for r in request[::40]], [17, 255, 71, 4])
            for layer in range(40):
                same_layer = [r for r in request if r["layer"] == layer]
                self.assertEqual(lab.stats(same_layer)["route_count"], 347 * 8)

    def test_original_image_example(self):
        a = [r for r in self.rows if r["case"] == "slipA"]
        _, introductory = load_trace()
        for original, full in zip(introductory, a[40:80]):
            self.assertEqual(original, {key: full[key] for key in original})
        image = lab.stats(a[40:80])
        self.assertEqual((image["route_count"], image["ssd_routes"]), (81600, 5951))
        self.assertEqual(image["ssd_bytes"], 2547900416)
        self.assertEqual(lab.stats(a)["ssd_bytes"], 4199571456)
        self.assertEqual(lab.stats(a)["ssd_routes"], 7747)
        self.assertEqual((image["read"], image["used"], image["unused"]), (1636, 1383, 253))

    def test_gpu_selection_is_not_weight_origin(self):
        r = self.rows[40]
        self.assertEqual(r["ssd_routes"], 629)
        self.assertEqual((r["ram_selected_routes"], r["ssd_selected_routes"], r["ssd_gpu_routes"]),
                         (753, 334, 1087))
        self.assertEqual(lab.stats(self.rows)["gpu_gt_ssd"], 844)

    def test_prefetch_can_hide_demand(self):
        r = self.rows[31]
        self.assertEqual((r["sources_line"], r["ssd_bytes"], r["used"], r["bytes"]),
                         (1956, 0, 1, 1912832))
        self.assertEqual(self.rows[40]["next_planned"], 28)
        r = self.rows[41]
        self.assertEqual((r["read"], r["used"], r["unused"], r["bytes"]),
                         (28, 19, 9, 35098624))
        self.assertEqual(lab.stats(self.rows)["zero_but_prefetched"], 76)

    def test_totals_and_cost(self):
        total = lab.stats(self.rows)
        self.assertEqual((total["route_count"], total["ssd_routes"], total["ssd_bytes"]),
                         (666240, 39489, 23580024832))
        self.assertEqual((total["planned"], total["issued"], total["read"], total["used"], total["unused"]),
                         (14197, 14144, 14144, 10896, 3248))
        self.assertAlmostEqual(total["wape"], .1495511095108591)
        visual = lab.stats([r for r in self.rows if r["batch"] == 1])
        self.assertEqual(visual["ssd_bytes"], 14166605824)
        self.assertAlmostEqual(visual["ssd_bytes"] / total["ssd_bytes"], .600788418372434)
        self.assertAlmostEqual(self.rows[75]["measured_us"] - self.rows[75]["predicted_us"], 124770.8)

    def test_bad_data(self):
        for k, v in (("ssd_routes", 0), ("layer", 0), ("vram_routes", 1), ("tokens", 71),
                     ("read", 50), ("planned", 32), ("used", 0), ("next_planned", 17),
                     ("ram_selected_routes", 100000), ("measured_us", float("nan")),
                     ("ssd_bytes", 0), ("bytes", 0), ("schedule_line", 8000)):
            damaged = self.rows.copy()
            damaged[41] = {**damaged[41], k: v}
            with self.subTest(field=k), self.assertRaises(ValueError):
                lab.validate(damaged)
        with self.assertRaises(ValueError):
            lab.validate(self.rows[:-1])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.log"
            path.write_bytes(b"unrelated log")
            with self.assertRaises(ValueError):
                lab.extract(path)

    def test_self_contained_page(self):
        page = (lab.HERE / "prefill.html").read_text(encoding="utf-8")
        data = re.search(r'<script id="records" type="text/plain">(.*?)</script>', page, re.S)[1]
        self.assertEqual(data, lab.to_csv(self.rows))
        self.assertEqual(data, (lab.HERE / "prefill.csv").read_text(encoding="utf-8"))
        self.assertNotRegex(page, r'https?://|file://|<script src=|fetch\(')
        self.assertEqual(hashlib.sha256(data.encode("utf-8")).hexdigest(), "a2c7ad0badc71090b1e80ae5c92cd2048bf774e7a41b6781c0571c43aea43843")


if __name__ == "__main__":
    unittest.main()
