"""Exercise the comparison path through real C++ plans, with local MNIST assets."""

import base64
import io
import json
import sys
import unittest
from pathlib import Path

ENGINE, BENCH, ROOT = (Path(value).resolve() for value in sys.argv[1:4])
BUILD_CONFIG = sys.argv[4]
sys.path.insert(0, str(ROOT / "tools"))

from mnist import read_pixels
from mnist_batch import experiment, read_fixture
from mnist_compare import compare_image, preprocess_image
from serve_web import Application


EXAMPLES = ROOT / "examples"
MODEL = EXAMPLES / "mnist.model"
TREE = ROOT / "results/optimizer.tree"
IMAGES = EXAMPLES / "mnist"
FIXTURE = IMAGES / "test-prefix-64.json.gz"


class ImagePreparation(unittest.TestCase):
    def test_reference_and_inversion(self):
        filename = IMAGES / "test-00000.pgm"
        pixels = read_pixels(filename)
        self.assertEqual(preprocess_image(filename.read_bytes()), (pixels, False))
        negative = b"P5\n28 28\n255\n" + bytes(255 - value for value in pixels)
        self.assertEqual(preprocess_image(negative), (pixels, True))
        with self.assertRaisesRegex(ValueError, "Штрих не виден"):
            preprocess_image(b"P5\n28 28\n255\n" + bytes(784))

    def test_photo_preprocessing(self):
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Optional Pillow for PNG/JPEG")
        image = Image.new("RGB", (160, 100), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 10, 22, 78), fill="black")
        source = io.BytesIO()
        image.save(source, "PNG")
        pixels, inverted = preprocess_image(source.getvalue())
        self.assertTrue(inverted)
        self.assertEqual(len(pixels), 784)
        self.assertEqual(pixels[:28], bytes(28))
        self.assertGreater(pixels[14 * 28 + 13], 230)

    def test_frozen_image_prefix(self):
        pixels, labels = read_fixture(FIXTURE)
        self.assertEqual(len(labels), 64)
        samples = json.loads((IMAGES / "reference.json").read_text())["samples"]
        for sample in samples:
            offset = sample["index"] * 784
            self.assertEqual(pixels[offset:offset + 784], read_pixels(IMAGES / sample["image"]))
            self.assertEqual(labels[sample["index"]], sample["label"])


@unittest.skipUnless(BUILD_CONFIG == "Release", "C++ timing requires Release")
class BenchmarkComparison(unittest.TestCase):
    def test_cpp_result_and_balanced_order(self):
        image = IMAGES / "test-00000.pgm"
        result = compare_image(image.read_bytes(), image.name, BENCH, MODEL, TREE,
                               IMAGES / "reference.json", series=6, target_us=20)
        runs = result["runs"]
        modes = ("separate", "learned", "fused")
        self.assertEqual([run["plan"]["mode"] for run in runs], list(modes))
        self.assertEqual([run["digits"] for run in runs], [[7], [7], [7]])
        self.assertTrue(all(run["vs_pytorch"]["within_tolerance"] for run in runs))
        self.assertTrue(all(run["vs_separate"]["same_digits"] for run in runs))
        candidate = runs[1]["plan"]["candidates"][0]
        self.assertEqual([len(run["plan"]["steps"]) for run in runs],
                         [5, 3 if candidate["strategy"] == "fused" else 5, 3])
        self.assertEqual(result["equivalent_fixed"], [candidate["strategy"]])
        self.assertEqual(candidate["features"], [1, 784, 128])
        order = []
        self.assertEqual(len(result["samples"]), 18)
        for series in range(6):
            samples = [sample for sample in result["samples"] if sample["series"] == series]
            self.assertEqual([sample["position"] for sample in samples], [0, 1, 2])
            self.assertTrue(all(sample["ns_per_run"] > 0 and sample["runs"] > 0 for sample in samples))
            order.append(tuple(sample["mode"] for sample in samples))
        self.assertEqual(len(set(order)), 6)

    def test_batch_matches_single_run(self):
        result = experiment(ENGINE, BENCH, MODEL, TREE, FIXTURE, ROOT / "results",
                            sizes=(1, 4), series=3, target_us=20)
        self.assertEqual([row["features"] for row in result["batches"]], [[1, 784, 128], [4, 784, 128]])
        self.assertTrue(all(row["seen_in_training"] is False for row in result["batches"]))
        for row in result["batches"]:
            for mode in row["modes"].values():
                self.assertEqual(mode["matches_single_digits"], row["M"])
                self.assertTrue(mode["vs_single"]["within_tolerance"])
        self.assertEqual(len(result["samples"]), 18)

    def test_uploaded_image_uses_same_backend(self):
        app = Application(ENGINE, EXAMPLES, ROOT / "results", BENCH)
        file = IMAGES / "test-00000.pgm"
        result = app.compare_digit({"source": "upload", "name": "my-image.pgm", "label": 7,
                                    "content": base64.b64encode(file.read_bytes()).decode(),
                                    "tree": TREE.name})
        self.assertEqual(result["image"]["label_source"], "user")
        self.assertEqual(result["image"]["pixels"], list(read_pixels(file)))
        self.assertTrue(all(run["digits"] == [7] for run in result["runs"]))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
