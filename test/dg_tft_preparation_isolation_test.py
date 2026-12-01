"""Regression: prep retry 2 must never be overlaid onto failed prep attempt 1."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.workflow.dg_tft.data_preparer import copy_dataset_to_data_prep
from src.workflow.dg_tft.operation_log import OperationLog, StageAttemptLog, AttemptTrigger
from src.workflow.dg_tft.orchestrator import _run_agent_stage, _build_handoff_history, run_workflow
from src.workflow.dg_tft.stages import get_stage_by_name
from test.dg_tft_agent_flow_test import _make_mock_ctx, _write_minimal_config


class PreparationIsolationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "output"
        self.output.mkdir()
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.ctx = _make_mock_ctx()
        _, self.rid, _ = self.ctx.workflow_man.create_run(str(self.raw), output_root=str(self.output))
        self.log = OperationLog(self.output)
        self.log.initialize(self.rid, "")
        self.counts = {}

    def prep_record(self, n, ok, filename):
        path = self.output / "data_prep" / f"attempt_{n}"
        path.mkdir(parents=True)
        (path / filename).write_text(f"measurements from preparation {n}")
        self.log.append_attempt("data-prep", StageAttemptLog(
            n=n, trigger=AttemptTrigger.INITIAL, ok=ok,
            handoff={"observations": [f"prep-{n}"]}, outputs={"dataset_dir": str(path)},
        ))
        return path

    def verify(self):
        return _run_agent_stage(self.ctx, self.rid, get_stage_by_name("verifier"),
                                str(self.output), str(self.raw), str(self.raw), "",
                                self.log, None, self.counts, 3)

    @patch("src.workflow.dg_tft.data_preparer.run_verifier_stage")
    def test_failed_prep_files_never_leak_into_successful_verification(self, verifier):
        old = self.prep_record(1, False, "IDVBG_all_train.xlsx")
        new = self.prep_record(2, True, "IDVBG_T20_train.xlsx")
        verifier.return_value = {"ok": True, "feedback": {"overall_ok": True}, "issues": []}
        directory, ok = self.verify()
        self.assertTrue(ok)
        self.assertEqual([p.name for p in Path(directory).iterdir()], ["IDVBG_T20_train.xlsx"])
        self.assertNotEqual(Path(directory), old)
        self.assertNotEqual(Path(directory), new)
        self.assertEqual([p.name for p in old.iterdir()], ["IDVBG_all_train.xlsx"])
        outputs = self.log.get_stage_attempts("verifier")[-1]["outputs"]
        self.assertEqual(outputs["source_preparation_attempt"], "2")
        self.assertEqual(outputs["source_dataset_dir"], str(new))
        history = _build_handoff_history(self.log)
        self.assertIn('Attempt 2 verifier feedback: {"overall_ok": true}', history)
        self.assertNotIn("Attempt 1 verifier feedback", history)

    @patch("src.workflow.dg_tft.data_preparer.run_verifier_stage")
    def test_recheck_gets_fresh_snapshot_even_after_interrupted_attempt(self, verifier):
        self.prep_record(1, True, "IDVBG_train.xlsx")
        verifier.return_value = {"ok": True, "feedback": {}, "issues": []}
        first, _ = self.verify()
        (Path(first) / "stale_train.xlsx").write_text("stale")
        self.counts["verifier_retries"] = 0  # Simulate interruption before counter persistence.
        second, _ = self.verify()
        self.assertNotEqual(first, second)
        self.assertEqual([p.name for p in Path(second).iterdir()], ["IDVBG_train.xlsx"])

    @patch("src.workflow.dg_tft.data_preparer.run_verifier_stage")
    def test_failed_latest_preparation_cannot_be_verified(self, verifier):
        self.prep_record(1, False, "IDVBG_train.xlsx")
        with self.assertRaisesRegex(RuntimeError, "unsuccessful"):
            self.verify()
        verifier.assert_not_called()

    def test_copy_refuses_overlay_without_changing_either_dataset(self):
        src, dst = self.root / "src", self.root / "dst"
        src.mkdir(); dst.mkdir()
        (src / "new.xlsx").write_text("new")
        (dst / "old.xlsx").write_text("old")
        with self.assertRaisesRegex(ValueError, "empty"):
            copy_dataset_to_data_prep(str(src), str(dst))
        self.assertEqual([p.name for p in dst.iterdir()], ["old.xlsx"])
        self.assertEqual((src / "new.xlsx").read_text(), "new")

    def run_retry_sequence(self, budget):
        self.ctx.agent_configs["DG_TFT_PREP_MAX_RETRIES"] = budget
        config = _write_minimal_config(str(self.root))
        prepared, verified = [], []

        def prepare(ctx, raw, dest, **kwargs):
            prepared.append(Path(dest))
            (Path(dest) / f"IDVBG_layout_{len(prepared)}_train.xlsx").write_text("same measurement")
            return {"ok": len(prepared) > 1, "handoff": {"observations": ["ready"]},
                    "error": "API failure" if len(prepared) == 1 else ""}

        def verify(ctx, dest, **kwargs):
            verified.append(Path(dest))
            self.assertEqual([p.name for p in Path(dest).iterdir()],
                             [f"IDVBG_layout_{len(prepared)}_train.xlsx"])
            return {"ok": len(verified) > 1, "feedback": {"overall_ok": len(verified) > 1},
                    "issues": ["needs repair"] if len(verified) == 1 else []}

        stages = [get_stage_by_name("data-prep"), get_stage_by_name("verifier")]
        with patch("src.workflow.dg_tft.orchestrator.get_stages", return_value=stages), \
             patch("src.workflow.dg_tft.orchestrator._compute_run_timeout", return_value=600), \
             patch("src.workflow.dg_tft.data_preparer.run_preparer_stage", side_effect=prepare), \
             patch("src.workflow.dg_tft.data_preparer.run_verifier_stage", side_effect=verify), \
             patch("src.workflow.dg_tft.orchestrator._spawn_agent_e"):
            result = run_workflow(self.ctx, self.rid, entry="full", config_path=config,
                                  dataset_dir=str(self.raw))
        return result, prepared, verified

    def test_verifier_failure_does_not_reset_preparer_attempt_number(self):
        (ok, summary), prepared, verified = self.run_retry_sequence(3)
        self.assertTrue(ok, summary)
        self.assertEqual([p.name for p in prepared], ["attempt_1", "attempt_2", "attempt_3"])
        self.assertEqual(len(set(verified)), 2)
        self.assertEqual([p.name for p in prepared[1].iterdir()], ["IDVBG_layout_2_train.xlsx"])

    def test_verifier_cannot_exceed_exhausted_preparation_budget(self):
        (ok, summary), prepared, verified = self.run_retry_sequence(2)
        self.assertFalse(ok)
        self.assertIn("Preparation retry budget exhausted", summary)
        self.assertEqual(len(prepared), 2)
        self.assertEqual(len(verified), 1)


if __name__ == "__main__":
    unittest.main()
