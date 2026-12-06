import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_gnn


class ReportIntegrityTest(unittest.TestCase):
    def test_partial_and_failed_runs_preserve_joint_results(self):
        prepared = {"mean": 0, "std": 1, "train_raw": []}
        with tempfile.TemporaryDirectory() as root:
            metrics = Path(root, "metrics")
            metrics.mkdir()
            joint = metrics / "METR-LA_gnn_results.json"
            joint.write_text("previous joint result")
            with patch.object(run_gnn.config, "RESULTS_DIR", root), \
                 patch.object(run_gnn, "prepare_dataset", return_value=prepared), \
                 patch.object(run_gnn, "build_graph", return_value={}), \
                 patch.object(run_gnn, "run_stgcn", return_value=({}, [], {})), \
                 patch.object(run_gnn, "run_dcrnn", side_effect=RuntimeError("failed")):
                run_gnn.run_gnn_on_dataset("METR-LA", models=("stgcn",))
                self.assertTrue((metrics / "METR-LA_gnn_stgcn_results.json").exists())
                with self.assertRaisesRegex(RuntimeError, "dcrnn"):
                    run_gnn.run_gnn_on_dataset("METR-LA")
                self.assertEqual(joint.read_text(), "previous joint result")
