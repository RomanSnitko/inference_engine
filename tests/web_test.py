"""Check the HTTP/JSON boundary with the built C++ engine."""

import csv
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ENGINE, ROOT = map(lambda value: Path(value).resolve(), sys.argv[1:3])
sys.path.insert(0, str(ROOT / "tools"))

from serve_web import Application, Handler


class WebContract(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.examples = Path(self.temp.name) / "examples"
        self.results = Path(self.temp.name) / "results"
        shutil.copytree(ROOT / "examples", self.examples)
        shutil.copytree(ROOT / "results", self.results)
        # The graph contract should hold even after the user replaces the trained tree.
        (self.results / "optimizer.tree").write_text(
            "inferforge-tree 1\n3\nsplit K 224 1 2\nleaf fused\nleaf separate\n")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.app = Application(ENGINE, self.examples, self.results)
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.options = {"model": "demo.model", "input": "demo.input", "mode": "learned",
                        "tree": "optimizer.tree"}

    def api(self, path, data=None, status=200):
        request = Request(self.base + path)
        if data is not None:
            request.add_header("Content-Type", "application/json")
            request.data = json.dumps(data).encode()
        try:
            response = urlopen(request, timeout=10)
        except HTTPError as error:
            response = error
        with response:
            self.assertEqual(response.status, status)
            return json.load(response)

    def cli_output(self, filename):
        output = subprocess.check_output(
            [ENGINE, "run", self.examples / "demo.model", filename, "learned",
             self.results / "optimizer.tree"], text=True)
        return [float(item) for line in output.splitlines()[1:] for item in line.split()]

    def test_real_graph_storage_and_decisions(self):
        self.assertIn("demo.model", self.api("/api/files")["models"])
        learned = self.api("/api/inspect", self.options)["plan"]
        fused = self.api("/api/inspect", {**self.options, "mode": "fused"})["plan"]
        separate = self.api("/api/inspect", {**self.options, "mode": "separate"})["plan"]
        for plan in (fused, separate):
            self.assertEqual(learned["graph"]["nodes"], plan["graph"]["nodes"])
        self.assertEqual([step["sourceNodes"] for step in learned["steps"]], [[0, 1, 2], [3], [4]])
        self.assertEqual([step["sourceNodes"] for step in separate["steps"]], [[0], [1], [2], [3], [4]])
        self.assertEqual(learned["steps"][0]["kernel"], "fusedMatMulAddRelu")
        self.assertEqual(learned["candidates"][0]["features"], [2, 4, 8])
        self.assertEqual(learned["candidates"][0]["trace"], "K=4 <= 224; fused")
        self.assertEqual(learned["candidates"][0]["decisionSource"], "tree")
        self.assertEqual(fused["candidates"][0]["decisionSource"], "user")
        self.assertEqual(fused["candidates"][0]["trace"], "")
        self.assertEqual(learned["workspaceBytes"], 144)
        self.assertEqual(separate["workspaceBytes"], 272)
        tensors = {tensor["name"]: tensor for tensor in learned["graph"]["tensors"]}
        self.assertEqual(tensors["hidden_product"]["storage"], "elided")
        self.assertEqual(tensors["hidden_sum"]["storage"], "elided")
        self.assertEqual(tensors["hidden"]["storage"], "workspace")
        self.assertEqual(tensors["W1"]["constant"]["shape"], [4, 8])
        self.assertEqual(len(tensors["W1"]["constant"]["values"]), 32)

        content = (self.examples / "demo.model").read_text()
        blocked = content.replace("output scores", 'node ReLU "ветка" hidden_sum\noutput scores')
        (self.examples / "blocked.model").write_text(blocked)
        plan = self.api("/api/inspect", {**self.options, "model": "blocked.model"})["plan"]
        self.assertEqual(len(plan["steps"]), 6)
        candidates = plan["candidates"]
        self.assertTrue(all(candidate["decisionSource"] == "dependency" for candidate in candidates))
        blocker_ids = candidates[0]["blockingValues"]
        self.assertEqual([plan["graph"]["tensors"][index]["name"] for index in blocker_ids],
                         ["hidden_sum"])
        self.assertEqual(plan["graph"]["tensors"][-1]["name"], '"ветка"')

    def test_run_two_inputs_and_errors(self):
        original = self.examples / "demo.input"
        edited = [3, -1, 3, 1, -2, 3, -1, 2]
        alternate = self.examples / "alternate.input"
        alternate.write_text("inferforge-tensor 1\n2 4\n" + " ".join(map(str, edited)))
        response = self.api("/api/run", {
            **self.options, "compare": True, "edited": {"shape": [2, 4], "values": edited},
        })
        first, second = response["runs"]
        self.assertEqual(first["output"]["values"], self.cli_output(original))
        self.assertEqual(second["output"]["values"], self.cli_output(alternate))
        self.assertEqual(second["input"]["values"], edited)
        self.assertNotEqual(first["output"], second["output"])
        response = self.api("/api/run", {
            **self.options, "edited": {"shape": [1, 8], "values": edited},
        }, 422)
        self.assertIn("input tensor shape", response["error"])
        (self.results / "broken.tree").write_text("invalid")
        response = self.api("/api/inspect", {**self.options, "tree": "broken.tree"}, 422)
        self.assertIn("inferforge-tree", response["error"])
        (self.examples / "broken.model").write_text("invalid")
        response = self.api("/api/inspect", {**self.options, "model": "broken.model"}, 422)
        self.assertIn("inferforge-model", response["error"])

    def test_experiment_reloads_artifacts(self):
        data = self.api("/api/experiment")
        with (self.results / "holdout.csv").open(newline="") as stream:
            expected = {
                tuple(map(int, (row["M"], row["K"], row["N"]))):
                (float(row["separate_ns"]), float(row["fused_ns"]))
                for row in csv.DictReader(stream)
            }
        measured = {
            tuple(form["shape"]): (form["separate"], form["fused"])
            for form in data["forms"] if form["split"] == "test"
        }
        self.assertEqual(measured, expected)
        (self.results / "optimizer.tree").write_text("inferforge-tree 1\n1\nleaf separate\n")
        (self.results / "network.csv").unlink(missing_ok=True)
        changed = self.api("/api/experiment")
        self.assertTrue(all(form["prediction"] == "separate" for form in changed["forms"]))
        self.assertEqual([form["winner"] for form in data["forms"]],
                         [form["winner"] for form in changed["forms"]])
        self.assertIn("network.csv", changed["networkError"])
        (self.results / "holdout.csv").unlink()
        self.assertIn("holdout.csv", self.api("/api/experiment", status=422)["error"])


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
