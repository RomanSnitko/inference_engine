#!/usr/bin/env python3
"""Compare static MNIST plans for seven batch sizes using the same image prefix."""

import argparse
import base64
import csv
import gzip
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

from mnist import ROOT, SIZE, digit_from_logits, pixel_tensor, run_engine, write_input
from mnist_compare import (DEFAULT_BENCH, DEFAULT_MODEL, DEFAULT_TREE, MODES, logit_agreement,
                           run_comparison, save_json)


BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64)
FIXTURE = ROOT / "examples/mnist/test-prefix-64.json.gz"


def write_batch_fixture(path, images, labels):
    count = max(BATCH_SIZES)
    data = {"split": "test", "start": 0, "count": count, "labels": list(labels[:count]),
            "pixels_base64": base64.b64encode(images[:count * SIZE * SIZE]).decode("ascii")}
    payload = json.dumps(data, separators=(",", ":")).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(payload, mtime=0))


def read_fixture(path):
    data = json.loads(gzip.decompress(path.read_bytes()))
    pixels = base64.b64decode(data["pixels_base64"], validate=True)
    if (data["split"] != "test" or data["start"] != 0 or data["count"] != max(BATCH_SIZES) or
            len(data["labels"]) != data["count"] or len(pixels) != data["count"] * SIZE * SIZE or
            any(type(label) is not int or not 0 <= label <= 9 for label in data["labels"])):
        raise ValueError("Некорректный набор первых 64 тестовых изображений MNIST.")
    return pixels, data["labels"]


def training_shapes(results):
    def read(path):
        with path.open(newline="") as stream:
            return {tuple(int(row[key]) for key in ("M", "K", "N")) for row in csv.DictReader(stream)}
    try:
        forms = read(results / "fragments.csv")
        holdout = read(results / "holdout.csv")
    except FileNotFoundError:
        return None
    if not holdout or not holdout < forms:
        raise ValueError("holdout.csv должен быть непустой частью fragments.csv.")
    return forms - holdout


def with_batch_size(model, size):
    updated, count = re.subn(r"^([ \t]*input[ \t]+[^\s#]+[ \t]+)1([ \t]+784[ \t]*(?:#.*)?)$",
                             lambda matched: matched[1] + str(size) + matched[2],
                             model, flags=re.MULTILINE)
    if count != 1:
        raise ValueError("Пакетный пример ожидает ровно одно объявление input [1,784].")
    return updated


def experiment(engine, bench, model, tree, fixture, results, sizes=BATCH_SIZES, series=30,
               target_us=3000):
    if not sizes or len(set(sizes)) != len(sizes) or any(size not in BATCH_SIZES for size in sizes):
        raise ValueError("Выберите уникальные размеры пакетов из 1, 2, 4, 8, 16, 32, 64.")
    pixels, labels = read_fixture(fixture)
    model_data = model.read_text(encoding="utf-8")
    trained = training_shapes(results)
    count = max(sizes)
    output_rows, samples = [], []
    inputs = pixel_tensor(pixels[:count * SIZE * SIZE])
    with tempfile.TemporaryDirectory(prefix="inferforge-batches-") as directory:
        base = Path(directory)
        input_path = base / "images.input"
        batch_model = base / "batch.model"
        single_logits = []
        for index in range(count):
            write_input(input_path, inputs[index * SIZE * SIZE:(index + 1) * SIZE * SIZE])
            single_logits.extend(run_engine(engine, model, input_path, "separate", tree))
        single_digits = [digit_from_logits(single_logits[i:i + 10]) for i in range(0, count * 10, 10)]

        for size in sizes:
            batch_model.write_text(with_batch_size(model_data, size), encoding="utf-8")
            write_input(input_path, inputs[:size * SIZE * SIZE])
            run = run_comparison(bench, batch_model, input_path, tree, series, target_us)
            learned = run["runs"][1]["plan"]["candidates"][0]
            item = {
                "M": size, "features": learned["features"], "choice": learned["strategy"],
                "trace": learned["trace"],
                "seen_in_training": tuple(learned["features"]) in trained if trained is not None else None,
                **{key: run[key] for key in ("best_fixed", "equivalent_fixed", "learned_matches_winner",
                                            "fused_minus_separate", "learned_minus_best", "learned_to_best")},
                "modes": {},
            }
            for mode in run["runs"]:
                if mode["output"]["shape"] != [size, 10]:
                    raise ValueError(f"Ожидался размер выхода [{size}, 10].")
                ns = mode["timing"]["median_ns"]
                item["modes"][mode["plan"]["mode"]] = {
                    **mode["timing"], "us_per_image": ns / (size * 1000),
                    "images_per_second": size * 1e9 / ns,
                    "steps": len(mode["plan"]["steps"]), "vs_separate": mode["vs_separate"],
                    "vs_single": logit_agreement(single_logits[:size * 10], mode["output"]["values"]),
                    "matches_single_digits": sum(a == b for a, b in zip(single_digits, mode["digits"])),
                    "correct_labels": sum(a == b for a, b in zip(labels, mode["digits"])),
                }
            samples.extend({"M": size, **sample} for sample in run["samples"])
            output_rows.append(item)

    return {
        "metadata": {**run["metadata"], "build": run["build"], "compiler": run["compiler"],
                     "series": series, "target_us": target_us, "atol": run["atol"], "rtol": run["rtol"],
                     "tree_sha256": hashlib.sha256(tree.read_bytes()).hexdigest(),
                     "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
                     "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
                     "selection": f"MNIST test indices [0, M), up to {count} unique images"},
        "batches": output_rows, "samples": samples,
    }


def print_table(result):
    data = result["metadata"]
    print(f"{data['cpu']} · {data['build']} {data['compiler']} · {data['series']} серий")
    print(" M  Дерево  Лучший   Медианы run(), мкс (sep / learned / fused)    мкс/кадр   кадр/с")
    for row in result["batches"]:
        modes = row["modes"]
        times = " / ".join(f"{modes[mode]['median_ns']/1000:7.2f}" for mode in MODES)
        learn = modes["learned"]
        print(f"{row['M']:2}  {row['choice']:8} {row['best_fixed']:8} {times}"
              f"                 {learn['us_per_image']:7.2f}   {learn['images_per_second']:8.0f}")
    rows = result["batches"]
    correct = sum(row["learned_matches_winner"] for row in rows)
    print(f"Дерево совпало с победителем по медиане на {correct}/{len(rows)} формах.")
    if all(row["best_fixed"] == rows[0]["best_fixed"] for row in rows):
        print(f"На всех формах быстрее фиксированный {rows[0]['best_fixed']}.")
    if len({row["trace"] for row in rows}) == 1:
        print("Общий путь дерева:", rows[0]["trace"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / "build/inferforge")
    parser.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tree", type=Path, default=DEFAULT_TREE)
    parser.add_argument("--fixture", type=Path, default=FIXTURE)
    parser.add_argument("--sizes", type=int, nargs="+", default=BATCH_SIZES)
    parser.add_argument("--series", type=int, default=30)
    parser.add_argument("--target-us", type=int, default=3000)
    parser.add_argument("--output", type=Path, default=ROOT / "build/mnist-batches")
    args = parser.parse_args()

    try:
        result = experiment(args.engine, args.bench, args.model, args.tree, args.fixture,
                            ROOT / "results", args.sizes, args.series, args.target_us)
        samples = result.pop("samples")
        save_json(args.output / "summary.json", result)
        with (args.output / "runs.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=samples[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(samples)
        print_table(result)
        if any(not mode["vs_single"]["within_tolerance"] or
               not mode["vs_separate"]["within_tolerance"] or
               not mode["vs_separate"]["same_digits"] or mode["matches_single_digits"] != row["M"]
               for row in result["batches"] for mode in row["modes"].values()):
            raise ValueError("Пакетные логиты или классы не совпали с одиночными.")
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
