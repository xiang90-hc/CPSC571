"""Tests for statistical units, matched comparisons and failed-task handling."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from spatial_ig.config import canonical_hash, file_hash

from spatial_ig.report import (
    average_repetitions, build_report, cluster_bootstrap, load_completed,
    paired_against_random, select_intervention_cases, summarize_patches, _behavior,
)


def patch(pair="pair0", task="t0", segment=0, method="path_ig", value=1., repeat=0):
    return dict(task_id=task, dataset="coco", split="test", pair_id=pair,
                sequence_id=task, role="ab", prompt_id=0, scope="segment",
                segment_index=segment, method=method, direction="raise", k=8,
                repeat=repeat, raw_delta=value, signed_delta=value,
                success=float(value > 0), baseline_delta=2., alignment="with", ig_passed=True)


class StatisticsTests(unittest.TestCase):
    def test_pairs_have_equal_weight_not_frames(self):
        rows = [patch(pair="many", task="a", segment=i, value=10.) for i in range(9)]
        rows += [patch(pair="one", task="b", value=0.)]
        result = summarize_patches(pd.DataFrame(rows), n_boot=200, seed=4)
        row = result[(result.metric == "signed_delta") & (result.alignment == "all")].iloc[0]
        self.assertEqual(row["mean"], 5.)  # frame weighting would incorrectly give 9
        self.assertEqual(row.n_pairs, 2)
        self.assertEqual(row.n_observations, 10)

    def test_random_is_averaged_before_strict_pairing(self):
        rows = []
        for pair, task, method_value, random_values in [
            ("one", "a", 5., [0., 2.]), ("two", "b", 7., [1., 3., 5., 7.])
        ]:
            rows.append(patch(pair=pair, task=task, value=method_value))
            rows += [patch(pair=pair, task=task, method="random", value=value, repeat=i)
                     for i, value in enumerate(random_values)]
        data = pd.DataFrame(rows)
        collapsed = average_repetitions(data)
        self.assertEqual(len(collapsed), 4)
        result = paired_against_random(data, n_boot=200, seed=4)
        row = result[(result.metric == "signed_delta") & (result.alignment == "all")].iloc[0]
        self.assertEqual(row["mean"], 3.5)  # ((5-1)+(7-4))/2
        self.assertEqual(row.n_observations, 2)
        self.assertEqual(row.n_pairs, 2)

    def test_missing_random_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no matching random"):
            paired_against_random(pd.DataFrame([patch()]))

    def test_one_pair_has_no_spurious_confidence_interval(self):
        result = cluster_bootstrap([1.25])
        self.assertEqual(result["mean"], 1.25)
        self.assertTrue(np.isnan(result["ci_low"]))
        self.assertTrue(np.isnan(result["ci_high"]))

    def test_bootstrap_reproducible(self):
        self.assertEqual(cluster_bootstrap([1, 3, 5, 9], 200, 71),
                         cluster_bootstrap([1, 3, 5, 9], 200, 71))

    def test_cases_include_effect_extremes_with_actual_outcomes(self):
        rows = [patch(task=task, value=value) for task, value in [("a", -1.), ("b", .1), ("c", 3.)]]
        rows += [{**row, "direction": "lower"} for row in rows]
        rows += [patch(task="random-only", method="random", value=100.)]
        rows += [{**patch(task="other-k", value=200.), "k": 32}]
        frame = pd.DataFrame(rows)
        cases = select_intervention_cases(frame, 8)
        self.assertEqual(len(cases), 4)
        self.assertEqual(set(cases.task_id), {"a", "c"})
        self.assertTrue((cases[cases.selection == "weakest"].success == 0).all())
        self.assertTrue((cases[cases.selection == "strongest"].success == 1).all())
        pd.testing.assert_frame_equal(cases, select_intervention_cases(frame.sample(frac=1, random_state=7), 8))

    def test_segment_cancellation_is_reported_separately(self):
        diagnostics = [{"task_id": "t0", "dataset": "coco", "split": "dev", "pair_id": "p",
                        "movement": "a_move", "cancellation": [{"ratio": .2, "segment_ratio": .8}]}]
        summary, _ = _behavior(pd.DataFrame(), diagnostics, 20, 42)
        values = summary.set_index("metric")["mean"].to_dict()
        self.assertEqual(values, {"path_cancellation": .2, "path_segment_cancellation": .8})


class ReportIntegrationTests(unittest.TestCase):
    def make_run(self, root):
        tasks = [dict(task_id=f"t{i}", dataset="coco", split="test", pair_id=f"pair{i}",
                      sequence_id=f"t{i}", movement="a_move", frames=[]) for i in range(2)]
        (root / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks))
        (root / "config.json").write_text(json.dumps({"model": {"backend": "mock"},
                                                      "statistics": {"bootstrap_samples": 20},
                                                      "experiment": {"main_k": 8}}))
        for i in range(2):
            directory = root / "tasks" / f"t{i}"
            directory.mkdir(parents=True)
            pd.DataFrame([patch(pair=f"pair{i}", task=f"t{i}", value=1.),
                          patch(pair=f"pair{i}", task=f"t{i}", method="random", value=0.)]
                         ).to_csv(directory / "patches.csv", index=False)
            pd.DataFrame([dict(task_id=f"t{i}", dataset="coco", split="test", pair_id=f"pair{i}",
                               sequence_id=f"t{i}", role=role, prompt_id=0, frame_index=j,
                               score=(1 if j == 0 else -1) * (1 if role == "ab" else -1),
                               label=("left" if j == 0 else "right") if role == "ab" else
                                     ("right" if j == 0 else "left"),
                               prediction=("left" if j == 0 else "right") if role == "ab" else
                                          ("right" if j == 0 else "left"), correct=True)
                          for role in ["ab", "ba"] for j in [0, 1]]).to_csv(directory / "curves.csv", index=False)
            (directory / "diagnostics.json").write_text(json.dumps({**tasks[i], "status": "complete",
                 "segments": [{"role": "ab", "prompt_id": 0, "segment_index": 0, "steps": 4,
                               "f0": 1, "f1": -1, "abs_error": 0, "rel_error": 0, "passed": True}],
                 "endpoint": [], "cancellation": []}))
            np.savez(directory / "attributions.npz", p0_ab_path=np.array([1, 2, -1, -2]),
                     p0_ba_path=np.array([-1, -2, 1, 2]), p0_ab_segments=np.array([[1, 2, -1, -2]]))
        self.seal(root, ["t0"])
        (root / "tasks" / "t1" / "error.json").write_text('{"error":"out of memory"}')

    def seal(self, root, completed):
        config = json.loads((root / "config.json").read_text())
        tasks = [json.loads(line) for line in (root / "tasks.jsonl").read_text().splitlines()]
        ready = {"config_hash": canonical_hash(config), "source_hash": "fixture-source",
                 "tasks_hash": file_hash(root / "tasks.jsonl")}
        (root / "ready.json").write_text(json.dumps(ready))
        for task in tasks:
            if task["task_id"] not in completed:
                continue
            directory = root / "tasks" / task["task_id"]
            fingerprint = canonical_hash({"config": ready["config_hash"],
                                          "source": ready["source_hash"], "task": task})
            outputs = {name: file_hash(directory / name) for name in
                       ["patches.csv", "curves.csv", "diagnostics.json", "attributions.npz"]}
            (directory / ".done.json").write_text(json.dumps({"fingerprint": fingerprint, "outputs": outputs}))

    def test_completed_csv_modified_after_marker_is_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_run(root)
            path = root / "tasks" / "t0" / "patches.csv"
            frame = pd.read_csv(path)
            frame["signed_delta"] = 999
            frame.to_csv(path, index=False)
            inventory, patches, _, _, tasks = load_completed(root)
            self.assertEqual(inventory.status.tolist(), ["invalid", "failed"])
            self.assertIn("output missing or changed", inventory.iloc[0].detail)
            self.assertTrue(patches.empty)
            self.assertFalse(tasks)

    def test_changed_run_configuration_invalidates_completion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_run(root)
            config = json.loads((root / "config.json").read_text())
            config["model"]["backend"] = "qwen"
            (root / "config.json").write_text(json.dumps(config))
            inventory, patches, _, _, _ = load_completed(root)
            self.assertEqual(inventory.iloc[0].status, "invalid")
            self.assertTrue(patches.empty)

    def test_translation_controls_excluded_from_primary_but_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_run(root)
            tasks = [json.loads(line) for line in (root / "tasks.jsonl").read_text().splitlines()]
            tasks[1]["movement"] = "both_move"
            (root / "tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks))
            directory = root / "tasks" / "t1"
            diag = json.loads((directory / "diagnostics.json").read_text())
            diag["movement"] = "both_move"
            (directory / "diagnostics.json").write_text(json.dumps(diag))
            frame = pd.read_csv(directory / "patches.csv")
            frame.loc[frame.method == "path_ig", "signed_delta"] = 100.
            frame.to_csv(directory / "patches.csv", index=False)
            (directory / "error.json").unlink()
            self.seal(root, ["t0", "t1"])
            build_report(root)
            main = pd.read_csv(root / "report" / "summary.csv")
            controls = pd.read_csv(root / "report" / "control_summary.csv")
            select = lambda d: d[(d.metric == "signed_delta") & (d.method == "path_ig") & (d.alignment == "all")].iloc[0]
            self.assertEqual(select(main)["mean"], 1.)
            self.assertEqual(select(controls)["mean"], 100.)
            self.assertEqual(select(main).n_pairs, 1)
            self.assertEqual(select(controls).n_pairs, 1)
            self.assertTrue((root / "report" / "control_paired_vs_random.csv").exists())
            self.assertTrue((root / "report" / "sensitivity_valid_ig.csv").exists())
            cases = pd.read_csv(root / "report" / "intervention_cases.csv")
            self.assertEqual(set(cases.task_id), {"t0"})

    def test_partial_outputs_without_done_marker_are_excluded_and_disclosed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_run(root)
            inventory, patches, _, _, tasks = load_completed(root)
            self.assertEqual(inventory.status.tolist(), ["complete", "failed"])
            self.assertEqual(set(patches.task_id), {"t0"})
            self.assertEqual(len(tasks), 1)
            report = build_report(root)
            self.assertTrue(report.exists())
            text = report.read_text()
            self.assertIn("INCOMPLETE RUN", text)
            self.assertIn("MOCK", text)
            status = json.loads((root / "report" / "report_status.json").read_text())
            self.assertFalse(status["complete"])
            self.assertEqual(status["completed_tasks"], 1)
            result = pd.read_csv(root / "report" / "summary.csv")
            self.assertTrue((result.n_pairs == 1).all())
            for name in ["summary.csv", "paired_vs_random.csv", "main_k8.csv", "completeness.csv",
                         "behavior.csv", "curves.png", "overview.png", "role_swap.png",
                         "intervention_cases.csv", "case_00.png"]:
                self.assertTrue((root / "report" / name).exists(), name)

    def test_vertical_reports_use_configured_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.make_run(root)
            config = json.loads((root / "config.json").read_text())
            config["model"].update(answer_positive="above", answer_negative="below")
            config["data"] = {"relation": "above_below"}
            (root / "config.json").write_text(json.dumps(config))
            path = root / "tasks" / "t0" / "curves.csv"
            frame = pd.read_csv(path)
            for name in ["label", "prediction"]:
                frame[name] = frame[name].replace({"left": "above", "right": "below"})
            frame.to_csv(path, index=False)
            self.seal(root, ["t0"])
            report = build_report(root)
            self.assertIn("logit(above)", report.read_text())
            behavior = pd.read_csv(root / "report" / "behavior.csv").set_index("metric")
            self.assertEqual(behavior.loc["endpoint_accuracy", "mean"], 1.)
            self.assertEqual(behavior.loc["endpoint_sign_flip_rate", "mean"], 1.)
            metadata = json.loads((root / "report" / "report_status.json").read_text())
            self.assertEqual(metadata["relation"], "above_below")
            cases = pd.read_csv(root / "report" / "intervention_cases.csv")
            self.assertEqual(cases.iloc[0].source_score, 1.)
            self.assertEqual(cases.iloc[0].patched_score, 2.)
            self.assertEqual(json.loads(cases.iloc[0].selected_tokens), [1, 0, 2, 3])

    def test_no_results_still_produces_honest_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tasks.jsonl").write_text(json.dumps({"task_id": "missing", "dataset": "coco"}))
            report = build_report(root)
            self.assertIn("0/1", report.read_text())
            self.assertIn("INCOMPLETE RUN", report.read_text())


if __name__ == "__main__":
    unittest.main()
