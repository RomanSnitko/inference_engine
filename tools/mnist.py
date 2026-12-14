#!/usr/bin/env python3
"""Run the MNIST example through InferForge. Uses only the Python standard library."""

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SIZE = 28
LABEL_COUNT = 10
PGM_HEADER = re.compile(
    rb"P5(?:\s|\#[^\r\n]*[\r\n])+28(?:\s|\#[^\r\n]*[\r\n])+"
    rb"28(?:\s|\#[^\r\n]*[\r\n])+255(?:\r\n|[ \t\r\n])"
)


def read_pixels(path):
    with path.open("rb") as stream:
        return pgm_pixels(stream.read(8193), str(path))


def pgm_pixels(content, source):
    header = PGM_HEADER.fullmatch(content[:-SIZE * SIZE])
    if not header or len(content) > 8192:
        raise ValueError(f"{source}: ожидается один PGM P5, 28 × 28, maxval 255, 784 байта пикселей.")
    return content[header.end():]


def pixel_tensor(pixels):
    return [struct.unpack("f", struct.pack("f", pixel / 255.0))[0] for pixel in pixels]


def write_input(path, values):
    columns = SIZE * SIZE
    if not values or len(values) % columns:
        raise ValueError("MNIST input must contain complete rows of 784 pixels.")
    path.write_text(f"inferforge-tensor 1\n{len(values) // columns} {columns}\n" +
                    " ".join(format(value, ".9g") for value in values) + "\n", encoding="ascii")


def scores_from_cli(output):
    header, *rows = output.splitlines()
    if header != "Output [1, 10]":
        raise ValueError(f"Ожидаются логиты формы [1, 10], движок вернул {header}.")
    return [float(value) for row in rows for value in row.split()]


def digit_from_logits(values):
    if len(values) != LABEL_COUNT or not all(math.isfinite(value) for value in values):
        raise ValueError("Ожидается ровно десять конечных логитов.")
    return max(range(LABEL_COUNT), key=values.__getitem__)


def known_image(path, pixels, manifest):
    if not manifest.is_file():
        return {}
    records = json.loads(manifest.read_text(encoding="utf-8"))["samples"]
    digest = hashlib.sha256(pixels).hexdigest()
    return next((record for record in records
                 if record["image"] == path.name and record["pixel_sha256"] == digest), {})


def run_engine(engine, model, input_path, mode, tree):
    command = [engine, "run", model, input_path, mode]
    if mode == "learned":
        command.append(tree)
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"InferForge завершился с кодом {result.returncode}.")
    return scores_from_cli(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--engine", type=Path, default=ROOT / "build/inferforge")
    parser.add_argument("--model", type=Path, default=ROOT / "examples/mnist.model")
    parser.add_argument("--mode", choices=("separate", "fused", "learned"), default="learned")
    parser.add_argument("--tree", type=Path, default=ROOT / "results/optimizer.tree")
    parser.add_argument("--write-input", type=Path, help="Save the normalized tensor for inferforge run")
    args = parser.parse_args()

    try:
        pixels = read_pixels(args.image)
        tensor = pixel_tensor(pixels)
        with tempfile.TemporaryDirectory(prefix="inferforge-mnist-") as directory:
            input_path = Path(directory) / "image.input"
            write_input(input_path, tensor)
            logits = run_engine(args.engine, args.model, input_path, args.mode, args.tree)
        if args.write_input:
            write_input(args.write_input, tensor)
        digit = digit_from_logits(logits)
        known = known_image(args.image, pixels, ROOT / "examples/mnist/reference.json")
        print(f"Изображение: {args.image}")
        if known:
            print(f"MNIST test, индекс {known['index']}, метка {known['label']}")
        print(f"Стратегия: {args.mode}\nЦифра: {digit}\nЛогиты:")
        for index, value in enumerate(logits):
            print(f"  {index}: {value:.9g}")
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
