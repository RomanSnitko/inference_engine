"""Offline regression for the published MNIST weights. Requires no PyTorch or downloads."""

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ENGINE, ROOT = (Path(value).resolve() for value in sys.argv[1:3])
sys.path.insert(0, str(ROOT / "tools"))

from mnist import digit_from_logits, pixel_tensor, read_pixels, run_engine, write_input
from serve_web import Application


EXAMPLES = ROOT / "examples"
MODEL = EXAMPLES / "mnist.model"
IMAGES = EXAMPLES / "mnist"
TREE = ROOT / "results/optimizer.tree"


class MnistExample(unittest.TestCase):
    def test_reference(self):
        samples = json.loads((IMAGES / "reference.json").read_text())["samples"]
        self.assertEqual([sample["index"] for sample in samples], list(range(6)))
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "image.input"
            for sample in samples:
                with self.subTest(index=sample["index"]):
                    pixels = read_pixels(IMAGES / sample["image"])
                    tensor = pixel_tensor(pixels)
                    self.assertEqual((len(tensor), min(tensor)), (784, 0.0))
                    self.assertTrue(math.isclose(max(tensor), max(pixels) / 255, rel_tol=1e-7))
                    write_input(input_path, tensor)
                    reference = sample["logits"]
                    separate = run_engine(ENGINE, MODEL, input_path, "separate", TREE)
                    for mode in ("separate", "fused", "learned"):
                        actual = separate if mode == "separate" else run_engine(
                            ENGINE, MODEL, input_path, mode, TREE)
                        self.assertEqual(len(actual), 10)
                        for value, expected, baseline in zip(actual, reference, separate):
                            self.assertTrue(math.isclose(value, expected, abs_tol=4e-5, rel_tol=1e-5),
                                            (mode, value, expected))
                            self.assertTrue(math.isclose(value, baseline, abs_tol=4e-5, rel_tol=1e-5))
                        self.assertEqual(digit_from_logits(actual), digit_from_logits(reference))

    def test_pgm_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.pgm"
            raster = bytes([10]) + bytes(783)
            path.write_bytes(b"P5\r\n# header comment\r\n28 28\r\n255\r\n" + raster)
            self.assertEqual(read_pixels(path), raster)
            for header, body in ((b"P2\n28 28\n255\n", raster),
                                 (b"P5\n28 27\n255\n", raster),
                                 (b"P5\n28 28\n256\n", raster),
                                 (b"P5\n28 28\n255\n", raster[:-1]),
                                 (b"P5\n28 28\n255\n", raster + b"\0")):
                path.write_bytes(header + body)
                with self.assertRaisesRegex(ValueError, "PGM P5"):
                    read_pixels(path)

    def test_web_uses_engine_and_pages_weights(self):
        application = Application(ENGINE, EXAMPLES, ROOT / "results")
        data = {"model": MODEL.name, "input": "test-00000.pgm", "mode": "learned",
                "tree": TREE.name}
        self.assertIn(data["input"], application.files()["images"])
        described = application.inference("inspect", data)
        result = application.inference("run-json", data)
        self.assertEqual(described["image"]["label"], 7)
        self.assertEqual(described["image"]["pixels"], list(read_pixels(IMAGES / data["input"])))
        self.assertEqual(described["runs"], [])
        self.assertEqual(result["runs"][0]["digit"], 7)
        candidate, = described["plan"]["candidates"]
        self.assertEqual(candidate["features"], [1, 784, 128])
        self.assertEqual(candidate["decisionSource"], "tree")
        w1 = next(value for value in described["plan"]["graph"]["tensors"] if value["name"] == "W1")
        self.assertEqual(w1["shape"], [784, 128])
        self.assertNotIn("constant", w1)
        preview = application.constant({**data, "name": "W1", "row": 780, "column": 126})
        self.assertEqual(preview["shape"], [4, 2])
        self.assertEqual(len(preview["values"]), 8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.input"
            write_input(path, pixel_tensor(read_pixels(IMAGES / data["input"])))
            full = json.loads(subprocess.check_output(
                [ENGINE, "inspect", MODEL, path, "learned", TREE], text=True))
        weights = full["plan"]["graph"]["tensors"][w1["id"]]["constant"]["values"]
        self.assertEqual(preview["values"],
                         [weights[row * 128 + col] for row in range(780, 784) for col in (126, 127)])


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
