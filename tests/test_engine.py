import io
import tempfile
import unittest

import cv2
import numpy as np

from app import app
from dataset_tools import build_dataset
from kolam_engine import generate, recognize_image, reconstruct, validate_generated


class EngineTests(unittest.TestCase):
    def test_generated_designs_are_valid(self):
        for rows, cols in ((3, 3), (4, 6), (7, 7), (16, 16)):
            for symmetry in ("none", "vertical", "horizontal", "rotational"):
                with self.subTest(rows=rows, cols=cols, symmetry=symmetry):
                    design = generate(rows, cols, symmetry, .6, 123)
                    report = validate_generated(design)
                    self.assertTrue(report["valid"], report)
                    self.assertEqual(report["dot_count"], rows * cols)

    def test_single_loop(self):
        design = generate(5, 5, loops="single", seed=10)
        self.assertEqual(validate_generated(design)["loops"], 1)

    def test_invalid_dot_is_rejected(self):
        design = generate(3, 3, seed=7)
        design["shapes"].pop(0)
        self.assertFalse(validate_generated(design)["valid"])

    def test_reconstruction_suggests_missing_mirror(self):
        design = {"grid_size": [2, 2], "engine": {"symmetry": "vertical"}, "shapes": [
            {"type": "path", "closed": False, "points": [{"x": 18, "y": 18}, {"x": 18, "y": 30}]}
        ]}
        result = reconstruct(design)
        self.assertEqual(len(result["suggestions"]), 1)
        self.assertEqual(result["suggestions"][0]["start"]["x"], 126)

    def test_image_baseline_and_bad_image(self):
        image = np.full((200, 200, 3), 255, np.uint8)
        for y in (50, 100, 150):
            for x in (50, 100, 150):
                cv2.circle(image, (x, y), 5, (0, 0, 0), -1)
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        report = recognize_image(encoded.tobytes())["analysis"]
        self.assertEqual(report["dot_count"], 9)
        self.assertEqual(report["grid"], [3, 3])
        rotated = cv2.warpAffine(image, cv2.getRotationMatrix2D((100, 100), 8, 1),
                                 (200, 200), borderValue=(255, 255, 255))
        rotated_report = recognize_image(cv2.imencode('.png', rotated)[1].tobytes())['analysis']
        self.assertEqual(rotated_report['grid'], [3, 3])
        with self.assertRaises(ValueError):
            recognize_image(b"not an image")

    def test_routes(self):
        client = app.test_client()
        self.assertEqual(client.get("/generate").status_code, 404)
        result = client.post("/api/generate", json={"rows": 5, "cols": 5})
        self.assertEqual(result.status_code, 200, result.json)
        self.assertTrue(result.json["analysis"]["valid"])
        for format_name, prefix in (("svg", b"<svg"), ("png", b"\x89PNG"), ("pdf", b"%PDF")):
            with self.subTest(format=format_name):
                exported = client.post(f"/api/export/{format_name}", json=result.json["design"])
                self.assertEqual(exported.status_code, 200)
                self.assertTrue(exported.data.startswith(prefix))
        self.assertEqual(client.get("/gallery?rows=x&cols=3").status_code, 400)
        bad = client.post("/api/process_image", data={"image": (io.BytesIO(b"bad"), "bad.png")}, content_type="multipart/form-data")
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(client.post('/api/save_kolam', json={}, environ_base={'REMOTE_ADDR': '192.0.2.1'}).status_code, 403)
        self.assertEqual(client.post('/api/save_kolam', json={}).status_code, 400)

    def test_dataset_keeps_variants_in_one_split(self):
        with tempfile.TemporaryDirectory() as directory:
            records = build_dataset(directory, 8)
            groups = {}
            for record in records:
                groups.setdefault(record['group'], set()).add(record['split'])
            self.assertTrue(records)
            self.assertTrue(all(len(splits) == 1 for splits in groups.values()))


if __name__ == "__main__":
    unittest.main()
