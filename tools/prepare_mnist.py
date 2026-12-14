#!/usr/bin/env python3
"""Export the pinned PyTorch checkpoint and optionally verify InferForge against it."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import struct
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from mnist import ROOT, SIZE, digit_from_logits, pixel_tensor, run_engine, write_input


REPOSITORY = "Zolisa/pytorch-mnist-tutorial"
REVISION = "fad8964f0780f6a2b85a8f61a0adcdc7ac5066cd"
WEIGHTS_SHA256 = "98443600f8808e4d9ffe9e502c5d87eca727fe1d075d214e5a15edea5d84f018"
WEIGHTS_URL = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/model.pth?download=true"
DATA_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
DATA_FILES = {
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
PARAMETERS = {"fc1.weight": (128, 784), "fc1.bias": (128,),
              "fc2.weight": (10, 128), "fc2.bias": (10,)}
EVALUATION_COUNT = 100
EXAMPLE_COUNT = 6
RTOL, ATOL = 1e-5, 4e-5
MODES = ("separate", "fused", "learned")


def checked_hash(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual}, expected {expected}")
    return actual


def fetch_or_reuse(path, url, expected):
    if path.is_file():
        checked_hash(path, expected)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(Request(url, headers={"User-Agent": "InferForge MNIST exporter"}), timeout=45) as source:
        content = source.read(2_000_001)
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected:
        raise ValueError(f"Invalid download from {url}: SHA-256 {actual}, expected {expected}")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(content)
    os.replace(temp.name, path)
    return path


def load_weights(torch, path):
    checked_hash(path, WEIGHTS_SHA256)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(weights, dict) or weights.keys() != PARAMETERS.keys():
        raise ValueError(f"Checkpoint keys must be {', '.join(PARAMETERS)}.")
    for key, shape in PARAMETERS.items():
        value = weights[key]
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or
                value.dtype != torch.float32 or not torch.isfinite(value).all().item()):
            raise ValueError(f"{key}: expected finite CPU float32 with shape {shape}.")
    return weights


def export(weights, path):
    constants = (
        ("W1", weights["fc1.weight"].T.contiguous()),
        ("b1", weights["fc1.bias"].reshape(1, 128)),
        ("W2", weights["fc2.weight"].T.contiguous()),
        ("b2", weights["fc2.bias"].reshape(1, 10)),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="ascii", dir=path.parent, delete=False) as stream:
        stream.write(f"inferforge-model 1\n# {REPOSITORY} @ {REVISION} (MIT)\n"
                     f"# Original model.pth SHA-256 {WEIGHTS_SHA256}\ninput pixels 1 784\n")
        for name, tensor in constants:
            rows, columns = tensor.shape
            values = " ".join(format(value, ".9g") for value in tensor.flatten().tolist())
            stream.write(f"const {name} {rows} {columns} {values}\n")
        stream.write("node MatMul hidden_product pixels W1\n"
                     "node Add hidden_sum hidden_product b1\nnode ReLU hidden hidden_sum\n"
                     "node MatMul logits_product hidden W2\nnode Add logits logits_product b2\n"
                     "output logits\n")
    os.replace(stream.name, path)


def test_split(cache):
    archives = [fetch_or_reuse(cache / filename, DATA_URL + filename, digest)
                for filename, digest in DATA_FILES.items()]
    images, labels = [gzip.decompress(path.read_bytes()) for path in archives]
    if (struct.unpack_from(">4I", images) != (2051, 10000, SIZE, SIZE) or
            struct.unpack_from(">2I", labels) != (2049, 10000) or
            len(images) != 16 + 10000 * SIZE * SIZE or len(labels) != 8 + 10000):
        raise ValueError("Unexpected MNIST test split headers.")
    return images[16:], labels[8:]


def verify(torch, weights, args):
    # Match the pinned simple_nn.py and load the original weights without transposition.
    class SimpleNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(784, 128)
            self.relu = torch.nn.ReLU()
            self.fc2 = torch.nn.Linear(128, 10)

        def forward(self, value):
            return self.fc2(self.relu(self.fc1(value.view(value.size(0), -1))))

    torch.set_num_threads(1)
    reference = SimpleNN().cpu()
    reference.load_state_dict(weights)
    reference.eval()
    images, labels = test_split(args.cache)
    max_reference = dict.fromkeys(MODES, 0.0)
    max_between = dict.fromkeys(MODES[1:], 0.0)
    matched = dict.fromkeys(MODES, 0)
    correct = dict.fromkeys(("pytorch", *MODES), 0)
    misclassified = []
    cases = []
    rows = []

    with tempfile.TemporaryDirectory(prefix="inferforge-eval-") as directory, torch.inference_mode():
        path = Path(directory) / "image.input"
        for index in range(EVALUATION_COUNT):
            pixels = images[index * SIZE * SIZE:(index + 1) * SIZE * SIZE]
            label = labels[index]
            values = pixel_tensor(pixels)
            write_input(path, values)
            expected = reference(torch.tensor([values], dtype=torch.float32)).flatten().tolist()
            expected_digit = digit_from_logits(expected)
            correct["pytorch"] += expected_digit == label
            if expected_digit != label:
                misclassified.append({"index": index, "label": label, "prediction": expected_digit})
            outputs = {mode: run_engine(args.engine, args.output, path, mode, args.tree)
                       for mode in MODES}
            row = [index, label, expected_digit, *expected]
            for mode, logits in outputs.items():
                gap = compare(logits, expected, index, mode + " vs PyTorch")
                max_reference[mode] = max(max_reference[mode], gap)
                prediction = digit_from_logits(logits)
                matched[mode] += prediction == expected_digit
                correct[mode] += prediction == label
                row.extend([prediction, gap, *logits])
                if mode != "separate":
                    gap = compare(logits, outputs["separate"], index, mode + " vs separate")
                    max_between[mode] = max(max_between[mode], gap)
            rows.append(row)

            if index < EXAMPLE_COUNT and args.examples:
                name = f"test-{index:05d}.pgm"
                args.examples.mkdir(parents=True, exist_ok=True)
                (args.examples / name).write_bytes(b"P5\n28 28\n255\n" + pixels)
                cases.append({"index": index, "label": label, "image": name,
                              "pixel_sha256": hashlib.sha256(pixels).hexdigest(),
                              "logits": expected})

    args.report.mkdir(parents=True, exist_ok=True)
    summary = {"selection": f"MNIST test indices 0..{EVALUATION_COUNT - 1}", "count": EVALUATION_COUNT,
               "pytorch": torch.__version__, "atol": ATOL, "rtol": RTOL,
               "max_abs_vs_pytorch": max_reference, "argmax_matches_pytorch": matched,
               "correct_vs_label": correct, "max_abs_vs_separate": max_between,
               "pytorch_misclassifications": misclassified}
    save_json(args.report / "verification.json", summary)
    with (args.report / "logits.csv").open("w", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        columns = ["index", "label", "pytorch_digit", *(f"pytorch_{i}" for i in range(10))]
        for mode in MODES:
            columns.extend([f"{mode}_digit", f"{mode}_max_abs", *(f"{mode}_{i}" for i in range(10))])
        writer.writerow(columns)
        writer.writerows(rows)
    if args.examples:
        save_json(args.examples / "reference.json", {
            "source": DATA_URL, "selection": f"MNIST test indices 0..{EXAMPLE_COUNT - 1}",
            "checkpoint_sha256": WEIGHTS_SHA256, "samples": cases,
        })
    print(json.dumps(summary, indent=2))


def compare(actual, expected, index, label):
    if len(actual) != 10 or not all(math.isclose(a, b, abs_tol=ATOL, rel_tol=RTOL)
                                    for a, b in zip(actual, expected)):
        raise ValueError(f"Logit mismatch at MNIST index {index} ({label}): {actual} vs {expected}")
    return max(abs(a - b) for a, b in zip(actual, expected))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Use a local copy of the pinned model.pth")
    parser.add_argument("--cache", type=Path, default=ROOT / "build/mnist-cache")
    parser.add_argument("--output", type=Path, default=ROOT / "examples/mnist.model")
    parser.add_argument("--verify", action="store_true", help="Compare indices 0..99 using PyTorch")
    parser.add_argument("--engine", type=Path, default=ROOT / "build/inferforge")
    parser.add_argument("--tree", type=Path, default=ROOT / "results/optimizer.tree")
    parser.add_argument("--report", type=Path, default=ROOT / "build/mnist-verification")
    parser.add_argument("--examples", type=Path, help="With --verify, export the first six PGMs and references")
    parser.add_argument("--batch-fixture", type=Path, help="Save the first 64 official test images")
    args = parser.parse_args()

    try:
        import torch

        path = args.checkpoint or fetch_or_reuse(args.cache / "model.pth", WEIGHTS_URL, WEIGHTS_SHA256)
        weights = load_weights(torch, path)
        export(weights, args.output)
        print(f"Exported {args.output} from {REPOSITORY}@{REVISION}, SHA-256 {WEIGHTS_SHA256}", flush=True)
        if args.verify:
            verify(torch, weights, args)
        if args.batch_fixture:
            from mnist_batch import write_batch_fixture
            write_batch_fixture(args.batch_fixture, *test_split(args.cache))
    except ImportError:
        parser.exit(1, "Install CPU PyTorch in the preparation environment.\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
