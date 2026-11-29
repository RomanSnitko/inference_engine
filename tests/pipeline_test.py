"""Exercise both tree branches and the benchmark-to-engine pipeline."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile


def run(*command):
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{command}: {result.stderr}")
    return result.stdout


def verify(condition, message):
    if not condition:
        raise RuntimeError(message)


def synthetic_data(path):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("M", "K", "N", "series", "separate_ns", "fused_ns",
                         "separate_runs", "fused_runs"))
        for m in (1, 2, 8, 16):
            for n in range(8, 12):
                for series in range(3):
                    fast, slow = 100 + series, 120 + series
                    timings = (slow, fast) if m <= 2 else (fast, slow)
                    writer.writerow((m, 4, n, series, *timings, 10, 10))


def main():
    engine, bench, source, config = sys.argv[1:]
    root = Path(source)
    examples = root / "examples"
    model = str(examples / "demo.model")
    inputs = str(examples / "demo.input")
    train = (sys.executable, str(root / "tools" / "train_optimizer.py"), "train")

    with tempfile.TemporaryDirectory() as directory:
        csv_path = str(Path(directory) / "fragments.csv")
        tree = str(Path(directory) / "optimizer.tree")
        holdout = str(Path(directory) / "holdout.csv")
        synthetic_data(Path(csv_path))
        summary = run(*train, csv_path, tree, engine, "--min-leaf", "1", "--holdout", holdout)
        verify("agreement: 16/16" in summary, summary)
        verify(run(engine, "predict", tree, "2", "4", "8", "16", "4", "8").split()
               == ["fused", "separate"], "C++ should visit opposite tree leaves")
        plan = run(engine, "plan", model, "learned", tree)
        verify("M=2 <=" in plan and "FusedMatMulAddReLU" in plan, plan)
        larger_model = Path(directory) / "larger.model"
        larger_model.write_text(Path(model).read_text().replace("input x 2 4", "input x 16 4"))
        plan = run(engine, "plan", str(larger_model), "learned", tree)
        verify("M=16 >" in plan and "FusedMatMulAddReLU" not in plan, plan)
        verify(run(engine, "run", model, inputs, "learned", tree) ==
               run(engine, "run", model, inputs, "separate"), "different demo results")

        if config == "Release":
            run(bench, "fragments", csv_path, "1729", "12", "3", "30")
            summary = run(*train, csv_path, tree, engine, "--holdout", holdout)
            verify("train: 9, test: 3" in summary and "agreement: 12/12" in summary, summary)
            run(engine, "plan", model, "learned", tree)
            network = str(Path(directory) / "network.csv")
            run(bench, "network", network, model, inputs, tree, "3", "30")
            run(sys.executable, str(root / "tools" / "train_optimizer.py"), "network", network)


if __name__ == "__main__":
    main()
