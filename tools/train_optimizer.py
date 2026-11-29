#!/usr/bin/env python3
"""Train the execution-strategy tree and evaluate it on unseen (M, K, N) tuples."""

import argparse
import csv
import math
import random
import statistics
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


FEATURES = ("M", "K", "N")
STRATEGIES = ("separate", "fused")
TIME_FIELDS = ("separate_ns", "fused_ns")


@dataclass
class Sample:
    shape: tuple
    times: tuple
    fused: bool
    agreement: float


@dataclass
class Split:
    feature: int
    threshold: int
    left: object
    right: object


def load_samples(path):
    groups = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            shape = tuple(int(row[feature]) for feature in FEATURES)
            series = int(row["series"])
            times = tuple(float(row[field]) for field in TIME_FIELDS)
            runs = tuple(int(row[name + "_runs"]) for name in STRATEGIES)
            if (min(shape) < 1 or min(runs) < 1 or series < 0 or
                    any(not math.isfinite(t) or t <= 0 for t in times)):
                raise ValueError(f"invalid measurement for {shape}, series {series}")
            if series in groups[shape]:
                raise ValueError(f"duplicate measurement for {shape}, series {series}")
            groups[shape][series] = times

    samples = []
    for shape, series in sorted(groups.items()):
        if len(series) < 3:
            raise ValueError(f"{shape} needs at least three measured series")
        separate, fused = map(statistics.median, zip(*series.values()))
        label = fused < separate
        agreement = statistics.mean((b < a) == label for a, b in series.values())
        samples.append(Sample(shape, (separate, fused), label, agreement))
    if len(samples) < 2:
        raise ValueError("need at least two unique shapes")
    return samples


def gini_cost(samples):
    positive = sum(sample.fused for sample in samples)
    return 2 * positive * (len(samples) - positive) / len(samples)


def fit(samples, depth, min_leaf):
    """Greedy binary CART, with deterministic feature and threshold tie-breaking."""
    leaf = sum(sample.fused for sample in samples) * 2 > len(samples)
    best_cost = gini_cost(samples)
    if depth == 0 or best_cost == 0 or len(samples) < 2 * min_leaf:
        return leaf

    best = None
    for feature in range(len(FEATURES)):
        ordered = sorted(samples, key=lambda sample: sample.shape[feature])
        for boundary in range(min_leaf, len(ordered) - min_leaf + 1):
            low = ordered[boundary - 1].shape[feature]
            high = ordered[boundary].shape[feature]
            if low == high:
                continue
            left, right = ordered[:boundary], ordered[boundary:]
            cost = gini_cost(left) + gini_cost(right)
            if cost < best_cost - 1e-12:
                best_cost = cost
                best = feature, (low + high) // 2, left, right

    if best is None:
        return leaf
    feature, threshold, left, right = best
    return Split(feature, threshold, fit(left, depth - 1, min_leaf),
                 fit(right, depth - 1, min_leaf))


def predict(tree, shape):
    while isinstance(tree, Split):
        tree = tree.left if shape[tree.feature] <= tree.threshold else tree.right
    return STRATEGIES[tree]


def export(tree, path):
    lines = []

    def visit(node):
        index = len(lines)
        lines.append("")
        if isinstance(node, Split):
            left, right = visit(node.left), visit(node.right)
            lines[index] = f"split {FEATURES[node.feature]} {node.threshold} {left} {right}"
        else:
            lines[index] = "leaf " + STRATEGIES[node]
        return index

    visit(tree)
    path.write_text(f"inferforge-tree 1\n{len(lines)}\n" + "\n".join(lines) + "\n",
                    encoding="utf-8")
    return len(lines)


def verify_cpp(engine, path, tree, samples):
    command = [str(engine.resolve()), "predict", str(path)]
    command.extend(str(dimension) for sample in samples for dimension in sample.shape)
    cpp = subprocess.run(command, capture_output=True, text=True, check=True).stdout.splitlines()
    python = [predict(tree, sample.shape) for sample in samples]
    if cpp != python:
        raise ValueError("C++ predictions differ from the trained Python tree")


def evaluate(tree, samples, output):
    counts = dict.fromkeys(("separate", "fused", "learned"), 0)
    totals = dict.fromkeys((*counts, "oracle"), 0.0)
    rows = []
    for sample in samples:
        learned = predict(tree, sample.shape)
        oracle = STRATEGIES[sample.fused]
        for name, choice in (("separate", "separate"), ("fused", "fused"),
                             ("learned", learned), ("oracle", oracle)):
            totals[name] += sample.times[STRATEGIES.index(choice)]
            if name != "oracle":
                counts[name] += choice == oracle
        rows.append((*sample.shape, *sample.times, sample.agreement, oracle, learned))

    if output:
        with output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow((*FEATURES, *TIME_FIELDS, "paired_agreement", "oracle", "learned"))
            writer.writerows(rows)

    print(f"Fused wins by median: {sum(s.fused for s in samples)}/{len(samples)}")
    stable = sum(s.agreement >= 0.75 for s in samples)
    print(f"Paired agreement >= 75%: {stable}/{len(samples)}")
    print(f"{'strategy':<10} {'sum (us)':>12} {'accuracy':>10} {'over oracle':>12}")
    for name, total in totals.items():
        accuracy = f"{counts[name] / len(samples):.1%}" if name in counts else "-"
        print(f"{name:<10} {total / 1000:12.3f} {accuracy:>10} "
              f"{total / totals['oracle'] - 1:12.2%}")


def train(args):
    samples = load_samples(args.csv)
    random.Random(args.seed).shuffle(samples)
    test_count = min(len(samples) - 1, max(1, round(len(samples) * args.test_fraction)))
    held_out, training = samples[:test_count], samples[test_count:]
    tree = fit(training, args.depth, args.min_leaf)
    node_count = export(tree, args.tree)
    verify_cpp(args.engine, args.tree, tree, samples)
    print(f"Split seed: {args.seed}, train: {len(training)}, test: {len(held_out)}")
    print(f"Exported {node_count} nodes, C++/Python agreement: {len(samples)}/{len(samples)}")
    evaluate(tree, sorted(held_out, key=lambda sample: sample.shape), args.holdout)


def summarize_network(path):
    groups = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            timing = float(row["ns_per_run"])
            if not math.isfinite(timing) or timing <= 0:
                raise ValueError("invalid network timing")
            groups[row["mode"]].append(timing)
    print(f"{'mode':<10} {'median (ns)':>12} {'Q1 (ns)':>12} {'Q3 (ns)':>12}")
    for mode in (*STRATEGIES, "learned"):
        values = groups[mode]
        if len(values) < 3:
            raise ValueError(f"missing network series for {mode}")
        q1, _, q3 = statistics.quantiles(values, method="inclusive")
        print(f"{mode:<10} {statistics.median(values):12.3f} {q1:12.3f} {q3:12.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("csv", type=Path)
    training.add_argument("tree", type=Path)
    training.add_argument("engine", type=Path)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--depth", type=int, default=3)
    training.add_argument("--min-leaf", type=int, default=5)
    training.add_argument("--test-fraction", type=float, default=0.25)
    training.add_argument("--holdout", type=Path)
    network = commands.add_parser("network")
    network.add_argument("csv", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "train":
            if not (0 <= args.depth <= 11 and args.min_leaf >= 1 and
                    0 < args.test_fraction < 1):
                raise ValueError("require depth 0..11, min-leaf >= 1, and test fraction in (0, 1)")
            train(args)
        else:
            summarize_network(args.csv)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"C++ optimizer check failed: {error.stderr}")
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
