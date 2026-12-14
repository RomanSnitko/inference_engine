#!/usr/bin/env python3
"""Serve the InferForge browser UI and forward engine operations to its local CLI."""

import argparse
import base64
import csv
import hashlib
import json
import math
import statistics
import subprocess
import tempfile
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from mnist import digit_from_logits, known_image, pixel_tensor, read_pixels, write_input
from mnist_batch import experiment as mnist_batch_experiment
from mnist_compare import compare_image
from train_optimizer import FEATURES, STRATEGIES, load_samples


ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "/": "index.html",
    "/style.css": "style.css",
    "/app.js": "app.js",
    "/diagram.js": "diagram.js",
    "/experiment.js": "experiment.js",
    "/compare.js": "compare.js",
}
CONTENT_TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
MAX_BODY_BYTES = 2_000_000


class EngineError(Exception):
    pass


def available(directory, suffix):
    return sorted(path.name for path in directory.glob(f"*{suffix}") if path.is_file())


def select_file(directory, name, suffix):
    if not isinstance(name, str) or name not in available(directory, suffix):
        raise ValueError(f"Выберите доступный файл {suffix}: {name}")
    return directory / name


def write_tensor(path, edited):
    if not isinstance(edited, dict):
        raise ValueError("Вход должен содержать форму и значения.")
    shape = edited.get("shape")
    values = edited.get("values")
    if (not isinstance(shape, list) or len(shape) != 2 or
            any(type(size) is not int or size < 1 for size in shape) or
            not isinstance(values, list) or math.prod(shape) != len(values) or
            any(type(value) not in (float, int) or not (-3.4028235e38 <= value <= 3.4028235e38)
                for value in values)):
        raise ValueError("Проверьте форму, число элементов и диапазон float32 входа.")
    path.write_text(
        f"inferforge-tensor 1\n{shape[0]} {shape[1]}\n" + " ".join(map(str, values)) + "\n",
        encoding="utf-8")


class Application:
    def __init__(self, engine, examples, results, bench=None):
        self.engine = engine
        self.examples = examples
        self.results = results
        self.bench = bench or engine.with_name("inferforge_bench" + engine.suffix)
        self.benchmark_lock = Lock()

    def files(self):
        return {
            "models": available(self.examples, ".model"),
            "inputs": available(self.examples, ".input"),
            "images": available(self.examples / "mnist", ".pgm"),
            "trees": available(self.results, ".tree"),
        }

    def call(self, *args):
        try:
            result = subprocess.run(
                [str(self.engine), *map(str, args)], capture_output=True, encoding="utf-8",
                timeout=30, check=False)
        except subprocess.TimeoutExpired as error:
            raise EngineError("Движок превысил лимит запроса (30 секунд).") from error
        except OSError as error:
            raise EngineError(f"Не удалось запустить C++ движок. Соберите проект. {error}") from error
        if result.returncode:
            raise EngineError(result.stderr.strip() or f"C++ движок завершился с кодом {result.returncode}.")
        return result.stdout

    def inference(self, command, data):
        model = select_file(self.examples, data.get("model"), ".model")
        mode = data.get("mode")
        if mode not in ("separate", "fused", "learned"):
            raise ValueError("Выберите режим separate, fused или learned.")
        options = [mode]
        if mode == "learned":
            options.append(select_file(self.results, data.get("tree"), ".tree"))
        if model.name == "mnist.model":
            return self.mnist(command, data.get("input"), model, options)
        inputs = select_file(self.examples, data.get("input"), ".input")
        if command == "inspect" or "edited" not in data:
            return json.loads(self.call(command, model, inputs, *options))
        with tempfile.TemporaryDirectory(prefix="inferforge-web-") as temp:
            edited = Path(temp) / "edited.input"
            write_tensor(edited, data["edited"])
            if data.get("compare") is True:
                return json.loads(self.call(command, model, inputs, *options, edited))
            return json.loads(self.call(command, model, edited, *options))

    def mnist(self, command, name, model, options):
        directory = self.examples / "mnist"
        image = select_file(directory, name, ".pgm")
        pixels = read_pixels(image)
        record = known_image(image, pixels, directory / "reference.json")
        with tempfile.TemporaryDirectory(prefix="inferforge-image-") as temp:
            path = Path(temp) / "image.input"
            write_input(path, pixel_tensor(pixels))
            result = json.loads(self.call(command + "-compact", model, path, *options))
        result["image"] = {"name": image.name, "shape": [28, 28], "pixels": list(pixels),
                           "index": record.get("index"), "label": record.get("label")}
        benchmark = self.mnist_benchmark(model)
        if benchmark:
            result["image"]["benchmark"] = benchmark
        for run in result["runs"]:
            if run["output"]["shape"] != [1, 10]:
                raise ValueError("Модель цифр должна возвращать логиты формы [1, 10].")
            run["digit"] = digit_from_logits(run["output"]["values"])
        return result

    def mnist_benchmark(self, model):
        archive = self.results / "mnist" / "benchmark-summary.json"
        try:
            benchmark = json.loads(archive.read_text(encoding="utf-8"))
            if benchmark["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest():
                return {key: benchmark[key] for key in ("cpu", "input", "network")}
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def compare_digit(self, data):
        tree = select_file(self.results, data.get("tree"), ".tree")
        directory = self.examples / "mnist"
        source = data.get("source")
        if source == "example":
            path = select_file(directory, data.get("name"), ".pgm")
            content = b"P5\n28 28\n255\n" + read_pixels(path)
            name, ink = path.name, "auto"
        elif source in ("draw", "upload"):
            name = "Рисунок" if source == "draw" else Path(data["name"]).name
            ink = "light" if source == "draw" else data.get("ink", "auto")
            content = base64.b64decode(data["content"], validate=True)
        else:
            raise ValueError("Выберите рисунок, файл или пример.")
        with self.benchmark_lock:
            return compare_image(content, name, self.bench, self.examples / "mnist.model", tree,
                                 directory / "reference.json", ink, data.get("label"))

    def compare_batches(self, data):
        tree = select_file(self.results, data.get("tree"), ".tree")
        with self.benchmark_lock:
            return mnist_batch_experiment(
                self.engine, self.bench, self.examples / "mnist.model", tree,
                self.examples / "mnist/test-prefix-64.json.gz", self.results)

    def constant(self, data):
        model = select_file(self.examples, data.get("model"), ".model")
        name, row, column = (data.get(key) for key in ("name", "row", "column"))
        if (not isinstance(name, str) or type(row) is not int or type(column) is not int or
                min(row, column) < 0):
            raise ValueError("Укажите имя тензора и неотрицательные координаты.")
        return json.loads(self.call("constant-json", model, name, row, column))

    def experiment(self):
        samples = load_samples(self.results / "fragments.csv")
        holdout = set()
        with (self.results / "holdout.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                shape = tuple(int(row[feature]) for feature in FEATURES)
                if shape in holdout:
                    raise ValueError("Повторяющаяся форма в holdout.csv.")
                holdout.add(shape)
        shapes = {sample.shape for sample in samples}
        if not holdout or not holdout < shapes:
            raise ValueError("holdout.csv должен задавать непустую тестовую часть fragments.csv.")
        tree = self.results / "optimizer.tree"
        predictions = self.call(
            "predict", tree, *(item for sample in samples for item in sample.shape)).splitlines()
        if len(predictions) != len(samples) or any(item not in STRATEGIES for item in predictions):
            raise EngineError("Движок вернул неполный набор прогнозов.")
        metadata_path = self.results / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
        if not isinstance(metadata, dict):
            raise ValueError("metadata.json должен содержать объект с описанием замера.")
        rows = [
            {"shape": sample.shape, "split": "test" if sample.shape in holdout else "train",
             "separate": sample.times[0], "fused": sample.times[1], "prediction": prediction,
             "winner": STRATEGIES[sample.fused], "agreement": sample.agreement}
            for sample, prediction in zip(samples, predictions)
        ]
        try:
            network = self.network()
            network_error = None
        except (OSError, ValueError, KeyError, csv.Error) as error:
            network, network_error = [], f"Нет доступных замеров полной сети. {error}"
        return {"metadata": metadata, "forms": rows, "network": network, "networkError": network_error}

    def network(self):
        timings = defaultdict(list)
        with (self.results / "network.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                value = float(row["ns_per_run"])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError("Некорректное время в network.csv.")
                timings[row["mode"]].append(value)
        summary = []
        for mode in (*STRATEGIES, "learned"):
            values = timings[mode]
            if len(values) < 3:
                raise ValueError(f"Недостаточно серий для {mode} в network.csv.")
            q1, _, q3 = statistics.quantiles(values, method="inclusive")
            summary.append({"mode": mode, "median": statistics.median(values),
                            "q1": q1, "q3": q3, "series": len(values)})
        return summary


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(content)

    def json_reply(self, status, value):
        self.reply(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode(),
                   "application/json")

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")

    def dispatch(self, method):
        port = self.server.server_port
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}") or (
                origin and origin != f"http://{host}"):
            self.json_reply(403, {"error": "Откройте интерфейс на локальном адресе сервера."})
            return
        route = urlsplit(self.path).path
        app = self.server.app
        try:
            if method == "GET" and route in ASSETS:
                path = ROOT / "web" / ASSETS[route]
                self.reply(200, path.read_bytes(), CONTENT_TYPES[path.suffix])
            elif method == "GET" and route == "/api/files":
                self.json_reply(200, app.files())
            elif method == "GET" and route == "/api/experiment":
                self.json_reply(200, app.experiment())
            elif method == "POST" and route in ("/api/inspect", "/api/run", "/api/constant",
                                                "/api/compare-digit", "/api/compare-batches"):
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Ожидается запрос JSON.")
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BODY_BYTES:
                    raise ValueError("Пустой запрос или превышен лимит 2 МБ.")
                payload = json.loads(self.rfile.read(size))
                if not isinstance(payload, dict):
                    raise ValueError("Ожидается объект JSON.")
                if route == "/api/constant":
                    self.json_reply(200, app.constant(payload))
                elif route == "/api/compare-digit":
                    self.json_reply(200, app.compare_digit(payload))
                elif route == "/api/compare-batches":
                    self.json_reply(200, app.compare_batches(payload))
                else:
                    command = "inspect" if route == "/api/inspect" else "run-json"
                    self.json_reply(200, app.inference(command, payload))
            else:
                self.json_reply(404, {"error": "Ресурс не найден."})
        except (EngineError, OSError, ValueError, KeyError, TypeError, csv.Error,
                subprocess.TimeoutExpired) as error:
            self.json_reply(422, {"error": str(error)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / "build" / "inferforge")
    parser.add_argument("--bench", type=Path, help="Benchmark binary, by default alongside the engine")
    parser.add_argument("--examples", type=Path, default=ROOT / "examples")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    engine = args.engine.resolve()
    if not engine.is_file():
        parser.error(f"Сначала соберите движок C++: {engine}")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.app = Application(engine, args.examples.resolve(), args.results.resolve(),
                                 args.bench.resolve() if args.bench else None)
        print(f"InferForge · http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
