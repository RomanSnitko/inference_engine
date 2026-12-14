#!/usr/bin/env python3
"""Recognize an image and compare three prepared InferForge plans."""

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path

from mnist import ROOT, SIZE, digit_from_logits, known_image, pgm_pixels, pixel_tensor, write_input


MODES = ("separate", "learned", "fused")
ATOL, RTOL = 4e-5, 1e-5
MAX_IMAGE_BYTES = 1_250_000
DEFAULT_BENCH = ROOT / "build/inferforge_bench"
DEFAULT_MODEL = ROOT / "examples/mnist.model"
DEFAULT_TREE = ROOT / "results/optimizer.tree"


def preprocess_image(content, ink="auto"):
    if not content or len(content) > MAX_IMAGE_BYTES:
        raise ValueError("Загрузите изображение размером до 1,25 МБ.")
    if ink not in ("auto", "light", "dark"):
        raise ValueError("Неизвестное направление яркости.")

    # The exact MNIST raster needs neither interpolation nor Pillow.
    try:
        pixels = pgm_pixels(content, "Image")
    except ValueError:
        pixels = None
    if pixels is not None:
        border = pixels[:SIZE] + pixels[-SIZE:] + pixels[::SIZE] + pixels[SIZE - 1::SIZE]
        invert = ink == "dark" or (ink == "auto" and statistics.mean(border) >= 128)
        result = bytes(255 - pixel for pixel in pixels) if invert else pixels
        if max(result) - min(result) < 24:
            raise ValueError("Штрих не виден. Проверьте рисунок и направление яркости.")
        return result, invert

    try:
        from PIL import Image, ImageOps
    except ImportError as error:
        raise ValueError("Для рисунков и PNG/JPEG установите Pillow: python3 -m pip install Pillow.") from error

    try:
        with Image.open(BytesIO(content), formats=("PNG", "JPEG", "PPM")) as source:
            if max(source.size) > 2048:
                raise ValueError("Допустимый размер изображения — до 2048 × 2048 пикселей.")
            rgba = ImageOps.exif_transpose(source).convert("RGBA")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("Ожидается изображение PGM, PNG или JPEG.") from error

    # Use a contrasting matte for RGBA glyphs. Auto assumes dark ink on transparent images.
    matte = 0 if ink == "light" else 255
    image = Image.alpha_composite(Image.new("RGBA", rgba.size, (matte, matte, matte, 255)),
                                  rgba).convert("L")
    width, height = image.size
    raster = image.tobytes()
    border = raster[:width] + raster[-width:] + raster[::width] + raster[width - 1::width]
    invert = ink == "dark" or (ink == "auto" and statistics.mean(border) >= 128)
    if invert:
        image = ImageOps.invert(image)
    if image.size == (SIZE, SIZE):
        if max(image.getextrema()) - min(image.getextrema()) < 24:
            raise ValueError("Штрих не виден. Проверьте рисунок и направление яркости.")
        return image.tobytes(), invert

    bounds = image.point(lambda value: 255 if value >= 24 else 0).getbbox()
    if not bounds or max(image.getextrema()) - min(image.getextrema()) < 24:
        raise ValueError("Штрих не виден. Нарисуйте цифру или проверьте направление яркости.")
    glyph = image.crop(bounds)
    scale = 20 / max(glyph.size)
    target = tuple(max(1, round(dimension * scale)) for dimension in glyph.size)
    glyph = glyph.resize(target, Image.Resampling.LANCZOS)
    frame = Image.new("L", (SIZE, SIZE))
    frame.paste(glyph, tuple((SIZE - dimension) // 2 for dimension in target))
    return frame.tobytes(), invert


def host_metadata():
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.partition(":")[0].strip() == "model name":
                cpu = line.partition(":")[2].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "system": f"{platform.system()} {platform.release()}",
            "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "threads": 1}


def stats(values):
    q1, _, q3 = statistics.quantiles(values, method="inclusive")
    return {"median_ns": statistics.median(values), "q1_ns": q1, "q3_ns": q3}


def logit_agreement(expected, actual):
    if len(expected) != len(actual):
        raise ValueError("Размеры массивов логитов различаются.")
    return {
        "max_abs": max((abs(a - b) for a, b in zip(expected, actual)), default=0.0),
        "within_tolerance": all(math.isclose(a, b, abs_tol=ATOL, rel_tol=RTOL)
                                for a, b in zip(expected, actual)),
    }


def run_comparison(bench, model, tensor, tree, series=24, target_us=2500):
    if type(series) is not int or type(target_us) is not int or not (
            3 <= series <= 120 and 1 <= target_us <= 20000):
        raise ValueError("Допустимы 3–120 серий и цель серии 1–20000 мкс.")
    result = subprocess.run(
        [str(bench), "compare", str(model), str(tensor), str(tree), str(series), str(target_us)],
        capture_output=True, text=True, timeout=45)
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Ошибка бенчмарка InferForge.")
    comparison = json.loads(result.stdout)
    by_mode = {run["plan"]["mode"]: run for run in comparison["runs"]}
    comparison["runs"] = [by_mode[mode] for mode in MODES]
    samples = {mode: {} for mode in MODES}
    for sample in comparison["samples"]:
        samples[sample["mode"]][sample["series"]] = sample["ns_per_run"]
    for mode, run in by_mode.items():
        run["timing"] = stats(list(samples[mode].values()))
        if len(run["plan"]["candidates"]) != 1:
            raise ValueError("Пример MNIST ожидает ровно один кандидат MatMul → Add → ReLU.")
        shape = run["output"]["shape"]
        if shape[1] != 10:
            raise ValueError("Модель MNIST должна выдавать десять логитов на строку.")
        values = run["output"]["values"]
        run["digits"] = [digit_from_logits(values[i:i + 10]) for i in range(0, len(values), 10)]

    base = by_mode["separate"]
    for run in comparison["runs"]:
        run["vs_separate"] = logit_agreement(base["output"]["values"], run["output"]["values"])
        run["vs_separate"]["same_digits"] = base["digits"] == run["digits"]
        run["speedup"] = base["timing"]["median_ns"] / run["timing"]["median_ns"]

    def paired_delta(mode, reference):
        delta = [samples[mode][index] - samples[reference][index] for index in range(series)]
        summary = stats(delta)
        summary["within_spread"] = summary["q1_ns"] <= 0 <= summary["q3_ns"]
        return summary

    best = min(("separate", "fused"), key=lambda mode: by_mode[mode]["timing"]["median_ns"])
    learned = by_mode["learned"]
    equivalent = [mode for mode in ("separate", "fused")
                  if learned["plan"]["steps"] == by_mode[mode]["plan"]["steps"]]
    comparison.update({
        "series": series, "target_us": target_us, "metadata": host_metadata(),
        "best_fixed": best, "equivalent_fixed": equivalent,
        "learned_matches_winner": best in equivalent,
        "fused_minus_separate": paired_delta("fused", "separate"),
        "learned_minus_best": paired_delta("learned", best),
        "learned_to_best": learned["timing"]["median_ns"] / by_mode[best]["timing"]["median_ns"],
        "atol": ATOL, "rtol": RTOL,
    })
    return comparison


def compare_image(content, name, bench, model, tree, manifest, ink="auto", label=None,
                  series=24, target_us=2500):
    if label is not None and (type(label) is not int or not 0 <= label <= 9):
        raise ValueError("Метка должна быть цифрой от 0 до 9.")
    pixels, inverted = preprocess_image(content, ink)
    record = known_image(Path(name), pixels, manifest)
    if record:
        label, label_source = record["label"], "mnist"
    else:
        label_source = "user" if label is not None else None
    with tempfile.TemporaryDirectory(prefix="inferforge-compare-") as directory:
        tensor = Path(directory) / "image.input"
        write_input(tensor, pixel_tensor(pixels))
        result = run_comparison(bench, model, tensor, tree, series, target_us)
    if any(run["output"]["shape"] != [1, 10] for run in result["runs"]):
        raise ValueError("Для одной картинки ожидается выход [1, 10].")
    result["image"] = {"name": name, "pixels": list(pixels), "index": record.get("index"),
                       "inverted": inverted, "label": label, "label_source": label_source,
                       "reference_logits": record.get("logits")}
    if record:
        for run in result["runs"]:
            run["vs_pytorch"] = logit_agreement(record["logits"], run["output"]["values"])
    return result


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tree", type=Path, default=DEFAULT_TREE)
    parser.add_argument("--ink", choices=("auto", "light", "dark"), default="auto")
    parser.add_argument("--label", type=int)
    parser.add_argument("--series", type=int, default=24)
    parser.add_argument("--target-us", type=int, default=2500)
    parser.add_argument("--report", type=Path, help="Save the full JSON, including plans and samples")
    parser.add_argument("--prepared", type=Path, help="Save the exact 28×28 raster as PGM P5")
    args = parser.parse_args()

    try:
        with args.image.open("rb") as stream:
            content = stream.read(MAX_IMAGE_BYTES + 1)
        result = compare_image(content, str(args.image), args.bench, args.model, args.tree,
                               ROOT / "examples/mnist/reference.json", args.ink, args.label,
                               args.series, args.target_us)
        if args.report:
            save_json(args.report, result)
        if args.prepared:
            args.prepared.write_bytes(b"P5\n28 28\n255\n" + bytes(result["image"]["pixels"]))
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Ошибка: {error}\n")

    image = result["image"]
    metadata = result["metadata"]
    print(f"{image['name']} · {metadata['cpu']} · {result['build']} {result['compiler']}")
    print(f"Метка: {image['label'] if image['label'] is not None else 'неизвестна'}")
    print("Стратегия  Слой 1   Шаги  Цифра    Медиана [Q1; Q3], мкс       Ускорение")
    for run in result["runs"]:
        timing = run["timing"]
        candidate = run["plan"]["candidates"][0]
        steps = len(run["plan"]["steps"])
        print(f"{run['plan']['mode']:9} {candidate['strategy']:8} {steps:4} {run['digits'][0]:6}  "
              f"{timing['median_ns']/1000:8.3f} [{timing['q1_ns']/1000:.3f}; "
              f"{timing['q3_ns']/1000:.3f}]   {run['speedup']:.3f}×")
    for run in result["runs"]:
        logits = " ".join(f"{index}:{value:.9g}" for index, value in enumerate(run["output"]["values"]))
        print(f"{run['plan']['mode']}: {logits}")

    equal_class = all(run["vs_separate"]["same_digits"] for run in result["runs"])
    equal_logits = all(run["vs_separate"]["within_tolerance"] for run in result["runs"])
    print(f"Классы совпали: {'да' if equal_class else 'нет'}. "
          f"Логиты в допуске: {'да' if equal_logits else 'нет'}. "
          f"Макс. |Δ| к separate: {max(run['vs_separate']['max_abs'] for run in result['runs']):.3g}.")
    if image["reference_logits"]:
        print("Максимальная разница логитов с PyTorch:",
              max(run["vs_pytorch"]["max_abs"] for run in result["runs"]))
    learned = result["runs"][1]["plan"]["candidates"][0]
    print("Путь дерева:", learned["trace"])
    print(f"Слияние: {result['runs'][2]['speedup']:.3f}× к separate.")
    print("Победитель по медиане среди фиксированных вариантов:", result["best_fixed"])
    print(f"Отношение времени learned к победителю: {result['learned_to_best']:.3f}×.")
    if result["equivalent_fixed"]:
        print("План learned совпадает с:", ", ".join(result["equivalent_fixed"]))
    if result["learned_minus_best"]["within_spread"]:
        print("Парный межквартильный интервал времени learned относительно лучшего включает ноль.")


if __name__ == "__main__":
    main()
