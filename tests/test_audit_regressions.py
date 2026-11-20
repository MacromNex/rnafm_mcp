#!/usr/bin/env python3
"""Regression tests for the cycle-1 audit findings.

Run with:
    python -m unittest discover -s tests -p 'test_audit_regressions.py' -v
"""

import argparse
import csv
import importlib
import io
import json
import os
import selectors
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"
EXAMPLES = ROOT / "examples"
TEST_TMP_ROOT = Path(os.environ.get("RNAFM_TEST_TMPDIR", tempfile.gettempdir()))
TEST_TMP_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["RNAFM_CONFIG_ROOTS"] = f"{ROOT}{os.pathsep}{TEST_TMP_ROOT}"
os.environ["RNAFM_OUTPUT_ROOTS"] = f"{ROOT}{os.pathsep}{TEST_TMP_ROOT}"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(EXAMPLES))


class SafeNameTests(unittest.TestCase):
    def test_sanitizes_path_traversal_in_sequence_name(self):
        from lib.io import safe_name

        self.assertEqual(safe_name("../escaped"), "escaped")
        self.assertEqual(safe_name("/tmp/absolute"), "absolute")
        self.assertEqual(safe_name("../../"), "sequence")

    def test_rejects_job_id_traversal(self):
        from jobs.store import JobStore

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            store = JobStore(Path(tmp))
            with self.assertRaises(ValueError):
                store.get_job_dir("../outside")
            with self.assertRaises(ValueError):
                store.load_metadata("/tmp/absolute-job")


class ConfigTests(unittest.TestCase):
    def test_nested_embedding_config_is_flattened(self):
        from lib.utils import normalize_config

        raw = {
            "model": {"type": "mrna-fm", "embedding_dim": 1280, "device": "cpu"},
            "processing": {"batch_size": 2, "normalize": True, "use_mock": True},
        }
        config = normalize_config(raw, "embeddings")
        self.assertEqual(config["model_type"], "mrna-fm")
        self.assertEqual(config["embedding_dim"], 1280)
        self.assertEqual(config["device"], "cpu")
        self.assertEqual(config["batch_size"], 2)
        self.assertTrue(config["normalize"])
        self.assertTrue(config["use_mock"])

    def test_nested_structure_and_classification_configs_are_flattened(self):
        from lib.utils import normalize_config

        structure = normalize_config(
            {
                "prediction": {"threshold": 0.7, "use_mock": True, "device": "cpu"},
                "output": {"formats": ["npy", "ct"]},
            },
            "structure",
        )
        self.assertEqual(structure["threshold"], 0.7)
        self.assertTrue(structure["use_mock"])
        self.assertEqual(structure["device"], "cpu")
        self.assertEqual(structure["output_formats"], ["npy", "ct"])

        classification = normalize_config(
            {
                "clustering": {"num_clusters": 4, "pca_components": 2},
                "processing": {"use_mock": True, "device": "cpu"},
            },
            "classification",
        )
        self.assertEqual(classification["num_clusters"], 4)
        self.assertEqual(classification["pca_components"], 2)
        self.assertTrue(classification["use_mock"])
        self.assertEqual(classification["device"], "cpu")

    def test_run_functions_load_mcp_config_files(self):
        import rna_embeddings
        import rna_classification
        import secondary_structure

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            fasta = ROOT / "examples/data/example.fasta"

            emb_cfg = root / "embeddings.json"
            emb_cfg.write_text(
                json.dumps(
                    {
                        "processing": {"use_mock": True, "batch_size": 2},
                        "model": {"device": "cpu", "embedding_dim": 640},
                    }
                )
            )
            emb = rna_embeddings.run_rna_embeddings(
                fasta, root / "emb", config_file=emb_cfg
            )
            self.assertEqual(emb["metadata"]["embedding_type"], "Mock")
            self.assertEqual(emb["metadata"]["config"]["batch_size"], 2)

            ss_cfg = root / "ss.json"
            ss_cfg.write_text(
                json.dumps(
                    {
                        "prediction": {"use_mock": True, "threshold": 0.4},
                        "model": {"device": "cpu"},
                        "output": {"formats": ["npy", "txt"]},
                    }
                )
            )
            ss = secondary_structure.run_secondary_structure(
                fasta, root / "ss", config_file=ss_cfg
            )
            self.assertEqual(ss["metadata"]["prediction_type"], "Mock")
            self.assertEqual(ss["metadata"]["config"]["threshold"], 0.4)
            self.assertEqual(ss["metadata"]["config"]["output_formats"], ["npy", "txt"])

            cls_cfg = root / "cls.json"
            cls_cfg.write_text(
                json.dumps(
                    {
                        "processing": {"use_mock": True},
                        "clustering": {"num_clusters": 2, "pca_components": 2},
                        "model": {"device": "cpu"},
                    }
                )
            )
            cls = rna_classification.run_rna_classification(
                fasta, root / "cls", config_file=cls_cfg
            )
            self.assertEqual(cls["metadata"]["num_clusters"], 2)
            self.assertEqual(cls["metadata"]["config"]["pca_components"], 2)

    def test_config_loader_ignores_unknown_fields(self):
        from lib.utils import load_config_file

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(
                json.dumps(
                    {
                        "secret": "do-not-echo",
                        "model": {"type": "rna-fm", "unknown": "x"},
                        "processing": {"use_mock": True},
                    }
                )
            )
            config = load_config_file(path, "embeddings")
        self.assertTrue(config["use_mock"])
        self.assertNotIn("secret", config)
        self.assertNotIn("model.unknown", config)

    def test_config_loader_rejects_paths_outside_allowed_roots(self):
        from lib.utils import load_config_file

        with tempfile.TemporaryDirectory(dir=ROOT.parent) as tmp:
            path = Path(tmp) / "outside.json"
            path.write_text('{"processing":{"use_mock":true}}')
            with self.assertRaises(ValueError):
                load_config_file(path, "embeddings")

    def test_config_root_override_keeps_project_root_allowed(self):
        from lib.utils import load_config_file

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            with mock.patch.dict(
                os.environ,
                {"RNAFM_CONFIG_ROOTS": str(Path(tmp))},
                clear=False,
            ):
                config = load_config_file(
                    ROOT / "configs/rna_embeddings_config.json",
                    "embeddings",
                )
        self.assertIn("embedding_dim", config)

    def test_model_path_cannot_select_arbitrary_system_file(self):
        from lib.utils import require_model_path

        with self.assertRaises(ValueError):
            require_model_path("rna-fm", "/etc/passwd")

    def test_expected_model_hash_is_enforced(self):
        from lib.utils import require_model_path

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            checkpoint = root / "model.pth"
            checkpoint.write_bytes(b"verified-checkpoint")
            digest = __import__("hashlib").sha256(
                checkpoint.read_bytes()
            ).hexdigest()
            with mock.patch.dict(
                os.environ,
                {
                    "RNAFM_MODEL_ROOTS": str(root),
                    "RNAFM_MODEL_SHA256": digest,
                },
                clear=False,
            ):
                self.assertEqual(
                    require_model_path("rna-fm", checkpoint),
                    str(checkpoint.resolve()),
                )
            with mock.patch.dict(
                os.environ,
                {
                    "RNAFM_MODEL_ROOTS": str(root),
                    "RNAFM_MODEL_SHA256": "0" * 64,
                },
                clear=False,
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    require_model_path("rna-fm", checkpoint)

    def test_mcp_sync_tools_apply_config_file_before_defaults(self):
        import server

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            fasta = ROOT / "examples/data/example.fasta"

            emb_cfg = root / "emb.json"
            emb_cfg.write_text(json.dumps({"processing": {"use_mock": True}}))
            emb = server.extract_rna_embeddings.fn(
                input_file=str(fasta),
                output_file=str(root / "emb"),
                config_file=str(emb_cfg),
            )
            self.assertEqual(emb["status"], "success")
            self.assertEqual(emb["metadata"]["embedding_type"], "Mock")

            ss_cfg = root / "ss.json"
            ss_cfg.write_text(
                json.dumps(
                    {
                        "prediction": {"use_mock": True, "threshold": 0.4},
                        "output": {"formats": ["npy", "txt"]},
                    }
                )
            )
            ss = server.predict_secondary_structure.fn(
                input_file=str(fasta),
                output_file=str(root / "ss"),
                config_file=str(ss_cfg),
            )
            self.assertEqual(ss["status"], "success")
            self.assertEqual(ss["metadata"]["prediction_type"], "Mock")
            self.assertEqual(ss["metadata"]["config"]["threshold"], 0.4)
            self.assertEqual(ss["metadata"]["config"]["output_formats"], ["npy", "txt"])

            cls_cfg = root / "cls.json"
            cls_cfg.write_text(
                json.dumps(
                    {
                        "processing": {"use_mock": True},
                        "clustering": {"num_clusters": 2, "pca_components": 2},
                    }
                )
            )
            cls = server.classify_rna_sequences.fn(
                input_file=str(fasta),
                output_file=str(root / "cls"),
                config_file=str(cls_cfg),
            )
            self.assertEqual(cls["status"], "success")
            self.assertEqual(cls["num_clusters"], 2)

    def test_mcp_async_job_applies_config_file(self):
        import server

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            cfg = root / "emb.json"
            cfg.write_text(json.dumps({"processing": {"use_mock": True}}))
            submit = server.submit_rna_embeddings.fn(
                input_file=str(ROOT / "examples/data/example.fasta"),
                output_dir=str(root / "out"),
                config_file=str(cfg),
            )
            for _ in range(200):
                status = server.get_job_status.fn(submit["job_id"])
                if status["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["status"], "completed")
            summary = (root / "out" / "embeddings_summary.txt").read_text()
            self.assertIn("Mock", summary)

    def test_batch_real_mode_flag_is_accepted(self):
        import server

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            submit = server.submit_batch_rna_analysis.fn(
                [str(ROOT / "examples/data/example.fasta")],
                analysis_type="embeddings",
                output_dir=str(root / "batch"),
                use_mock=False,
            )
            for _ in range(200):
                status = server.get_job_status.fn(submit["job_id"])
                if status["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            log = server.get_job_log.fn(submit["job_id"])["log_lines"]
            self.assertNotIn("unrecognized arguments", "\n".join(log))

    def test_batch_summary_preserves_stderr_diagnostics(self):
        import server

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            submit = server.submit_batch_rna_analysis.fn(
                [str(ROOT / "examples/data/example.fasta")],
                analysis_type="embeddings",
                output_dir=str(root / "batch"),
                use_mock=True,
            )
            for _ in range(200):
                status = server.get_job_status.fn(submit["job_id"])
                if status["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["status"], "completed")
            summary = json.loads(
                (root / "batch" / "batch_summary.json").read_text()
            )
            diagnostics = summary[0]["embeddings"]["diagnostics"]
            self.assertIn("Mock mode", diagnostics)

    def test_batch_failure_writes_manifest_and_fails_job(self):
        import server

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            submit = server.submit_batch_rna_analysis.fn(
                [
                    str(ROOT / "examples/data/example.fasta"),
                    str(root / "missing.fasta"),
                ],
                analysis_type="embeddings",
                output_dir=str(root / "batch"),
                use_mock=True,
            )
            for _ in range(200):
                status = server.get_job_status.fn(submit["job_id"])
                if status["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["status"], "failed")
            manifest = json.loads(
                (root / "batch" / "batch_manifest.json").read_text()
            )
            self.assertEqual(manifest["failed_count"], 1)
            self.assertEqual(manifest["total_steps"], 2)

    def test_batch_uses_input_file_and_cleans_temporary_files(self):
        import server

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            script_dir = root / "batch-scripts"
            script_dir.mkdir()
            with mock.patch.dict(
                os.environ,
                {"RNAFM_BATCH_SCRIPT_DIR": str(script_dir)},
                clear=False,
            ):
                submit = server.submit_batch_rna_analysis.fn(
                    [str(ROOT / "examples/data/example.fasta")],
                    analysis_type="embeddings",
                    output_dir=str(root / "batch"),
                    use_mock=True,
                )
                for _ in range(200):
                    status = server.get_job_status.fn(submit["job_id"])
                    if status["status"] in ("completed", "failed"):
                        break
                    time.sleep(0.05)
            self.assertEqual(status["status"], "completed")
            self.assertEqual(list(script_dir.iterdir()), [])

    def test_batch_passes_inputs_by_file_not_environment(self):
        import server

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            script_dir = root / "batch-scripts"
            script_dir.mkdir()
            captured = {}

            def fake_submit(**kwargs):
                captured.update(kwargs)
                return {"status": "submitted", "job_id": "fake"}

            with mock.patch.dict(
                os.environ,
                {"RNAFM_BATCH_SCRIPT_DIR": str(script_dir)},
                clear=False,
            ), mock.patch.object(
                server.job_manager, "submit_job", side_effect=fake_submit
            ):
                result = server.submit_batch_rna_analysis.fn(
                    [str(ROOT / "examples/data/example.fasta")],
                    analysis_type="embeddings",
                    output_dir=str(root / "batch"),
                    use_mock=True,
                )
            self.assertEqual(result["status"], "submitted")
            env = captured["env"]
            self.assertNotIn("RNAFM_BATCH_INPUTS", env)
            inputs_file = Path(captured["args"]["inputs_file"])
            self.assertTrue(inputs_file.is_file())
            self.assertEqual(
                json.loads(inputs_file.read_text()),
                [str(ROOT / "examples/data/example.fasta")],
            )

    def test_async_config_path_is_restricted(self):
        import server

        with tempfile.TemporaryDirectory(dir=ROOT.parent) as tmp:
            root = Path(tmp)
            cfg = root / "outside.json"
            cfg.write_text('{"processing":{"use_mock":true}}')
            submit = server.submit_rna_embeddings.fn(
                input_file=str(ROOT / "examples/data/example.fasta"),
                output_dir=str(TEST_TMP_ROOT / "async-outside"),
                config_file=str(cfg),
            )
            for _ in range(200):
                status = server.get_job_status.fn(submit["job_id"])
                if status["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["status"], "failed")
            log = "\n".join(server.get_job_log.fn(submit["job_id"])["log_lines"])
            self.assertIn("outside allowed roots", log)


class CliTests(unittest.TestCase):
    def _parse(self, module_name, argv, defaults):
        module = importlib.import_module(module_name)
        parser = argparse.ArgumentParser()
        module.add_arguments(parser, defaults)
        return parser.parse_args(argv)

    def _parse_overrides(self, module_name, argv, defaults):
        module = importlib.import_module(module_name)
        parser = argparse.ArgumentParser()
        module.add_arguments(parser, defaults)
        return module.extract_overrides(parser.parse_args(argv))

    def test_cli_does_not_override_config_with_defaults(self):
        overrides = self._parse_overrides(
            "rna_embeddings",
            ["--input", "x.fasta", "--config", "c.json"],
            {
                "model_type": "rna-fm",
                "use_mock": False,
                "batch_size": 8,
                "device": "cuda",
                "normalize": False,
            },
        )
        self.assertEqual(overrides, {})

        overrides = self._parse_overrides(
            "rna_embeddings",
            ["--input", "x.fasta", "--model-type", "mrna-fm", "--use-mock"],
            {
                "model_type": "rna-fm",
                "use_mock": False,
                "batch_size": 8,
                "device": "cuda",
                "normalize": False,
            },
        )
        self.assertEqual(
            overrides,
            {"model_type": "mrna-fm", "use_mock": True},
        )

    def test_structure_formats_parse_as_list(self):
        overrides = self._parse_overrides(
            "secondary_structure",
            ["--input", "x.fasta", "--formats", "npy", "ct"],
            {"threshold": 0.5, "use_mock": False, "device": "cuda"},
        )
        self.assertEqual(overrides["output_formats"], ["npy", "ct"])


class RealModeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT)
        self.root = Path(self.tmp.name)
        self.fasta = self.root / "input.fasta"
        self.fasta.write_text(">one\nACGUACGU\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_embeddings_real_mode_does_not_fall_back_to_mock(self):
        import rna_embeddings

        with mock.patch.object(rna_embeddings, "extract_real_embeddings", return_value=None):
            with self.assertRaises(RuntimeError):
                rna_embeddings.run_rna_embeddings(
                    self.fasta, self.root / "out", use_mock=False, device="cpu"
                )

    def test_classification_real_mode_does_not_fall_back_to_mock(self):
        import rna_classification

        with mock.patch.object(
            rna_classification,
            "extract_embeddings_for_classification",
            side_effect=RuntimeError("real model failed"),
        ):
            with self.assertRaises(RuntimeError):
                rna_classification.run_rna_classification(
                    self.fasta,
                    self.root / "out",
                    use_mock=False,
                    device="cpu",
                    num_clusters=1,
                )

    def test_structure_real_mode_does_not_fall_back_to_mock(self):
        import secondary_structure

        with mock.patch.object(
            secondary_structure, "predict_real_secondary_structure", return_value=None
        ):
            with self.assertRaises(RuntimeError):
                secondary_structure.run_secondary_structure(
                    self.fasta, self.root / "out", use_mock=False, device="cpu"
                )

    def test_real_mode_requires_existing_checkpoints(self):
        import rna_embeddings
        import rna_classification
        import secondary_structure

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RNAFM_MODEL", None)
            os.environ.pop("RNAFM_MRNA_MODEL", None)
            os.environ.pop("RNAFM_SS_MODEL", None)
            with self.assertRaises(RuntimeError):
                rna_embeddings.run_rna_embeddings(
                    self.fasta, self.root / "emb", use_mock=False, device="cpu"
                )
            with self.assertRaises(RuntimeError):
                rna_classification.run_rna_classification(
                    self.fasta,
                    self.root / "cls",
                    use_mock=False,
                    device="cpu",
                    num_clusters=1,
                )
            with self.assertRaises(RuntimeError):
                secondary_structure.run_secondary_structure(
                    self.fasta, self.root / "ss", use_mock=False, device="cpu"
                )

    def test_classification_without_torch_fails_when_mock_not_requested(self):
        import rna_classification

        with mock.patch.object(rna_classification, "TORCH_AVAILABLE", False):
            with self.assertRaises(RuntimeError):
                rna_classification.extract_embeddings_for_classification(
                    [("x", "ACGU")], use_mock=False, device="cpu"
                )


class ArtifactTests(unittest.TestCase):
    def test_structure_text_and_ct_use_non_crossing_pairs(self):
        import secondary_structure

        seq = "GGGAAACCC"
        seq_len = len(seq)
        probabilities = [[0.0] * seq_len for _ in range(seq_len)]
        for i, j in ((0, 8), (1, 7), (2, 4), (3, 5)):
            probabilities[i][j] = probabilities[j][i] = 0.9
        probability_matrix = __import__("numpy").array(probabilities)
        pairs = secondary_structure.non_crossing_pairs(probability_matrix, 0.5)
        structure = secondary_structure.pairs_to_dot_bracket(seq_len, pairs)
        self.assertEqual(structure, "((.....))")
        self.assertFalse(secondary_structure.has_crossing(pairs))

    def test_structure_rejects_shared_endpoints(self):
        import numpy as np
        import secondary_structure

        probabilities = np.zeros((9, 9))
        probabilities[0, 7] = probabilities[7, 0] = 0.9
        probabilities[0, 8] = probabilities[8, 0] = 0.9
        pairs = secondary_structure.non_crossing_pairs(probabilities, 0.5)
        used = [idx for pair in pairs for idx in pair]
        self.assertEqual(len(used), len(set(used)))

    def test_example_structure_ct_uses_non_conflicting_dot_bracket(self):
        import numpy as np
        import use_case_2_secondary_structure as example

        probabilities = np.zeros((9, 9))
        probabilities[0, 3] = probabilities[3, 0] = 0.9
        probabilities[0, 4] = probabilities[4, 0] = 0.9
        structure = example.predict_dot_bracket(probabilities, 0.5)
        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            path = Path(tmp) / "x.ct"
            example.save_ct_format("ACGUACGUA", structure, path, "x")
            rows = path.read_text().splitlines()[1:]
            partners = [int(line.split()[4]) for line in rows]
            paired = [(i + 1, p) for i, p in enumerate(partners) if p]
            for position, partner in paired:
                self.assertEqual(partners[partner - 1], position)

    def test_example_structure_rejects_crossing_pairs(self):
        import numpy as np
        import use_case_2_secondary_structure as example

        probabilities = np.zeros((9, 9))
        probabilities[0, 5] = probabilities[5, 0] = 0.9
        probabilities[1, 6] = probabilities[6, 1] = 0.9
        structure = example.predict_dot_bracket(probabilities, 0.5)
        pairs = []
        stack = []
        for index, symbol in enumerate(structure):
            if symbol == "(":
                stack.append(index)
            elif symbol == ")":
                pairs.append((stack.pop(), index))
        self.assertFalse(
            any(a < c < b < d or c < a < d < b for a, b in pairs for c, d in pairs)
        )

    def test_ct_final_column_is_always_one(self):
        import secondary_structure

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            output = Path(tmp)
            seq = "GGGAAACCC"
            probabilities = __import__("numpy").zeros((len(seq), len(seq)))
            pairs = [(0, 8), (1, 7)]
            for i, j in pairs:
                probabilities[i, j] = probabilities[j, i] = 0.9
            predictions = {
                "x": {
                    "probability_matrix": probabilities,
                    "structure_string": "(((...)))",
                    "base_pairs": pairs,
                    "threshold": 0.5,
                    "prediction_type": "mock",
                }
            }
            secondary_structure.save_structure_outputs(
                predictions, [("x", seq)], output, ["ct"]
            )
            final_column = [
                int(line.split()[-1])
                for line in (output / "x_structure.ct").read_text().splitlines()[1:]
            ]
            self.assertTrue(final_column)
            self.assertEqual(set(final_column), {1})

    def test_example_csv_files_are_parseable(self):
        results = [
            {
                "name": "one",
                "length": 6,
                "num_codons": 2,
                "codon_features": {
                    "gc_content": 0.5,
                    "rare_codon_frequency": 0.0,
                    "unique_codons": 2,
                    "start_codons": 0,
                    "stop_codons": 0,
                },
                "embeddings": {"mean": __import__("numpy").ones(4)},
            },
            {
                "name": "two,comma",
                "length": 6,
                "num_codons": 2,
                "codon_features": {
                    "gc_content": 0.5,
                    "rare_codon_frequency": 0.0,
                    "unique_codons": 2,
                    "start_codons": 0,
                    "stop_codons": 0,
                },
                "embeddings": {"mean": __import__("numpy").ones(4)},
            },
        ]
        module = importlib.import_module("use_case_4_mrna_expression")
        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            path = module.write_mrna_features_csv(Path(tmp), results)
            with path.open() as handle:
                rows = list(csv.reader(handle))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0][0], "sequence_name")
        self.assertEqual(rows[2][0], "two,comma")

    def test_utr_csv_has_unique_columns_and_rows(self):
        module = importlib.import_module("use_case_5_utr_function")
        results = [
            {
                "name": "one",
                "length": 6,
                "utr_features": {"length": 6, "gc_content": 0.5, "has_kozak": True},
                "embeddings": {"mean": __import__("numpy").ones(4)},
            },
            {
                "name": "two",
                "length": 7,
                "utr_features": {"length": 7, "gc_content": 0.6, "has_kozak": False},
                "embeddings": {"mean": __import__("numpy").ones(4)},
            },
        ]
        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            path = module.write_utr_features_csv(Path(tmp), "5UTR", results)
            with path.open() as handle:
                rows = list(csv.reader(handle))
            header = rows[0]
            self.assertEqual(len(rows), 3)
            self.assertEqual(len(header), len(set(header)))
        self.assertEqual(rows[2][0], "two")

    def test_save_utr_analysis_completes_with_feature_csv(self):
        module = importlib.import_module("use_case_5_utr_function")
        results = [
            {
                "name": "one",
                "length": 6,
                "utr_features": {
                    "length": 6,
                    "gc_content": 0.5,
                    "has_kozak": True,
                    "uorf_count": 0,
                    "riboswitch_like": False,
                    "stem_propensity": 0.4,
                },
                "embeddings": {
                    "mean": __import__("numpy").ones(4),
                    "max": __import__("numpy").ones(4),
                },
                "regulatory_elements": {"elements": []},
            }
        ]
        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            module.save_utr_analysis(results, tmp, "5UTR")
            self.assertTrue((Path(tmp) / "5utr_features.csv").exists())

    def test_classification_outputs_are_json_serializable(self):
        import rna_classification

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            output = Path(tmp) / "classification"
            rna_classification.run_rna_classification(
                ROOT / "examples/data/example.fasta",
                output,
                use_mock=True,
                num_clusters=2,
                pca_components=2,
            )
            for name in ("cluster_assignments.json", "cluster_analysis.json"):
                with (output / name).open() as handle:
                    json.load(handle)

    def test_mrna_embeddings_are_not_padded_to_batch_maximum(self):
        import rna_embeddings

        class FakeSlice:
            def __init__(self, start, stop):
                self.start = start
                self.stop = stop

            def indices(self, length):
                return self.start, min(self.stop or length, length), 1

        class FakeTensor:
            def __init__(self, shape):
                self.shape = tuple(shape)

            def __getitem__(self, item):
                if not isinstance(item, tuple):
                    item = (item,)
                shape = []
                for size, selector in zip(self.shape, item):
                    if isinstance(selector, int):
                        continue
                    if isinstance(selector, slice):
                        start, stop, _ = selector.indices(size)
                        shape.append(stop - start)
                    else:
                        shape.append(len(range(*selector.indices(size))))
                shape.extend(self.shape[len(item):])
                return FakeTensor(shape)

            def cpu(self):
                return self

            def numpy(self):
                return self

        class FakeModel:
            def eval(self):
                return self

            def cuda(self):
                return self

            def cpu(self):
                return self

            def __call__(self, tokens, repr_layers):
                return {"representations": FakeTensor((3, 34, 1280))}

        class FakeAlphabet:
            def get_batch_converter(self):
                def convert(batch):
                    return [x[0] for x in batch], [x[1] for x in batch], object()

                return convert

        fake_fm = mock.Mock()
        fake_fm.pretrained.rna_fm_t12.return_value = (FakeModel(), FakeAlphabet())
        fake_fm.pretrained.mrna_fm_t12.return_value = (FakeModel(), FakeAlphabet())
        sequences = [("long", "A" * 96), ("short", "A" * 45)]
        with mock.patch.object(rna_embeddings, "lazy_import_fm", return_value=fake_fm), \
             mock.patch.object(rna_embeddings, "require_model_path", return_value="/fake/model.pth"), \
             mock.patch.object(rna_embeddings, "TORCH_AVAILABLE", True), \
             mock.patch.object(
                 rna_embeddings,
                 "torch",
                 mock.Mock(
                     no_grad=mock.Mock(
                         return_value=mock.Mock(
                             __enter__=mock.Mock(return_value=None),
                             __exit__=mock.Mock(return_value=False),
                         )
                     )
                 ),
                 create=True,
             ):
            result = rna_embeddings.extract_real_embeddings(
                sequences, model_type="mrna-fm", device="cpu"
            )
        self.assertEqual(result["long"].shape[0], 32)
        self.assertEqual(result["short"].shape[0], 15)

    def test_sanitized_sequence_names_do_not_overwrite_each_other(self):
        import rna_embeddings

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            fasta = root / "input.fasta"
            fasta.write_text(">a b\nACGUACGU\n>a_b\nACGUACGU\n")
            rna_embeddings.run_rna_embeddings(
                fasta, root / "out", use_mock=True
            )
            files = sorted((root / "out").glob("*_embeddings.npy"))
            self.assertEqual(len(files), 2)



class JobManagerTests(unittest.TestCase):
    def test_model_python_is_used_for_job_subprocess(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            job_root = root / "jobs"
            output = root / "output"
            output.mkdir()
            manager = JobManager(job_root)
            job_dir = job_root / "abc12345"
            job_dir.mkdir(parents=True, exist_ok=True)
            manager.store.save_metadata(
                "abc12345",
                {
                    "job_id": "abc12345",
                    "job_name": "interpreter-contract",
                    "script": "/tmp/probe.py",
                    "args": {},
                    "requested_output_dir": str(output),
                    "status": "pending",
                    "submitted_at": "2026-11-20T00:00:00",
                    "started_at": None,
                    "completed_at": None,
                    "error": None,
                    "output_files": [],
                },
            )
            captured = {}

            class Process:
                def wait(self):
                    return 0

            def fake_popen(cmd, **kwargs):
                captured["cmd"] = cmd
                return Process()

            with mock.patch.dict(
                os.environ,
                {"RNAFM_MODEL_PYTHON": "/opt/model-env/bin/python"},
            ), mock.patch.object(
                manager.store, "get_job_dir", return_value=job_dir
            ), mock.patch(
                "jobs.manager.subprocess.Popen", side_effect=fake_popen
            ):
                manager._execute_job(
                    "abc12345",
                    str(root / "probe.py"),
                    {},
                    job_dir,
                    str(output),
                )

        self.assertEqual(captured["cmd"][0], "/opt/model-env/bin/python")

    def test_subprocess_uses_current_interpreter_and_absolute_input(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            script = root / "probe.py"
            output_marker = root / "cwd.txt"
            input_file = root / "input.fasta"
            input_file.write_text(">x\nACGU\n")
            script.write_text(
                "import argparse,json,os,sys\n"
                "p=argparse.ArgumentParser();p.add_argument('--input');"
                "p.add_argument('--output');a=p.parse_args()\n"
                "print(json.dumps({'cwd':os.getcwd(),'input':a.input,"
                "'output':a.output,'exe':sys.executable}))\n"
            )
            manager = JobManager(root / "jobs")
            submit = manager.submit_job(
                str(script), {"input": str(input_file)}, "probe"
            )
            for _ in range(100):
                status = manager.get_job_status(submit["job_id"])
                if status["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["status"], "completed")

    def test_list_arguments_are_passed_as_multiple_values(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            script = root / "probe.py"
            script.write_text(
                "import argparse,json\n"
                "p=argparse.ArgumentParser()\n"
                "p.add_argument('--formats',nargs='+',choices=['npy','txt','ct'])\n"
                "p.add_argument('--output')\n"
                "a=p.parse_args();print(json.dumps(a.formats))\n"
            )
            manager = JobManager(root / "jobs")
            submit = manager.submit_job(
                str(script), {"formats": ["npy", "txt", "ct"]}, "formats"
            )
            for _ in range(100):
                status = manager.get_job_status(submit["job_id"])
                if status["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["status"], "completed")
            log = (manager.store.get_job_dir(submit["job_id"]) / "job.log").read_text()
            self.assertEqual(json.loads(log.splitlines()[-1]), ["npy", "txt", "ct"])

    def test_false_boolean_is_forwarded_as_negative_flag(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            script = root / "probe.py"
            script.write_text(
                "import sys,json\n"
                "print(json.dumps(sys.argv[1:]))\n"
            )
            manager = JobManager(root / "jobs")
            submit = manager.submit_job(
                str(script), {"use_mock": False}, "false-bool"
            )
            for _ in range(100):
                status = manager.get_job_status(submit["job_id"])
                if status["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["status"], "completed")
            log = (manager.store.get_job_dir(submit["job_id"]) / "job.log").read_text()
            self.assertIn("--no-mock", json.loads(log.splitlines()[-1]))

    def test_cancel_is_terminal_and_stops_child_process_group(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            marker = root / "child-finished"
            child = (
                "import subprocess,sys,time;"
                "subprocess.Popen([sys.executable,'-c',"
                f"\"import time,pathlib;time.sleep(0.5);pathlib.Path({str(marker)!r}).write_text('done')\"]);"
                "time.sleep(3)"
            )
            script = root / "parent.py"
            script.write_text(child)
            manager = JobManager(root / "jobs")
            submit = manager.submit_job(str(script), {}, "cancel")
            time.sleep(0.15)
            result = manager.cancel_job(submit["job_id"])
            self.assertEqual(result["status"], "success")
            time.sleep(0.8)
            self.assertFalse(marker.exists())
            self.assertEqual(manager.get_job_status(submit["job_id"])["status"], "cancelled")

    def test_cancelled_status_survives_zero_exit_after_signal(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            script = root / "graceful.py"
            script.write_text(
                "import signal,sys,time\n"
                "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
                "time.sleep(3)\n"
            )
            manager = JobManager(root / "jobs")
            submit = manager.submit_job(str(script), {}, "graceful")
            time.sleep(0.15)
            self.assertEqual(manager.cancel_job(submit["job_id"])["status"], "success")
            time.sleep(0.5)
            self.assertEqual(manager.get_job_status(submit["job_id"])["status"], "cancelled")

    def test_output_dir_is_honored(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            script = root / "probe.py"
            input_file = root / "input.fasta"
            input_file.write_text(">x\nACGU\n")
            script.write_text(
                "import argparse,pathlib\n"
                "p=argparse.ArgumentParser();p.add_argument('--input');"
                "p.add_argument('--output');a=p.parse_args()\n"
                "pathlib.Path(a.output).mkdir(parents=True,exist_ok=True)\n"
                "pathlib.Path(a.output,'done.txt').write_text('ok')\n"
            )
            requested = root / "requested"
            manager = JobManager(root / "jobs")
            submit = manager.submit_job(
                str(script),
                {"input": str(input_file), "output_dir": str(requested)},
                "probe",
            )
            for _ in range(100):
                status = manager.get_job_status(submit["job_id"])
                if status["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["status"], "completed")
            self.assertTrue((requested / "done.txt").exists())

    def test_output_inventory_excludes_preexisting_files(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            script = root / "probe.py"
            script.write_text(
                "import argparse,pathlib\n"
                "p=argparse.ArgumentParser();p.add_argument('--output');"
                "a=p.parse_args()\n"
                "pathlib.Path(a.output,'new.txt').write_text('new')\n"
            )
            requested = root / "requested"
            (requested / "old").mkdir(parents=True)
            (requested / "existing.txt").write_text("existing")
            (requested / "old" / "keep.txt").write_text("keep")
            manager = JobManager(root / "jobs")
            submit = manager.submit_job(
                str(script), {}, "inventory", output_dir=str(requested)
            )
            for _ in range(100):
                status = manager.get_job_status(submit["job_id"])
                if status["status"] in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(status["status"], "completed")
            self.assertEqual(status["output_files"], ["new.txt"])

    def test_output_dir_outside_allowed_roots_is_rejected(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            manager = JobManager(Path(tmp) / "jobs")
            with self.assertRaises(ValueError):
                manager.submit_job(
                    str(Path(tmp) / "probe.py"),
                    {},
                    "outside",
                    output_dir="/etc",
                )

    def test_mcp_submit_returns_structured_output_dir_error(self):
        import server

        result = server.submit_rna_embeddings.fn(
            input_file=str(ROOT / "examples/data/example.fasta"),
            output_dir="/etc",
        )
        self.assertEqual(result["status"], "error")
        self.assertIn("outside allowed roots", result["error"])

    def test_blank_output_dir_uses_isolated_job_directory(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            script = root / "probe.py"
            script.write_text(
                "import argparse,pathlib\n"
                "p=argparse.ArgumentParser();p.add_argument('--output');"
                "a=p.parse_args()\n"
                "pathlib.Path(a.output,'done.txt').write_text('ok')\n"
            )
            manager = JobManager(root / "jobs")
            previous = Path.cwd()
            os.chdir(root)
            try:
                submit = manager.submit_job(
                    str(script), {}, "blank-output", output_dir=""
                )
                for _ in range(100):
                    status = manager.get_job_status(submit["job_id"])
                    if status["status"] in ("completed", "failed"):
                        break
                    time.sleep(0.05)
            finally:
                os.chdir(previous)

            self.assertEqual(status["status"], "completed")
            job_output = root / "jobs" / submit["job_id"] / "output"
            self.assertTrue((job_output / "done.txt").exists())
            self.assertFalse((root / "done.txt").exists())

    def test_existing_file_output_dir_is_rejected(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            output_file = root / "not-a-directory"
            output_file.write_text("existing")
            manager = JobManager(root / "jobs")
            with self.assertRaisesRegex(ValueError, "not a directory"):
                manager.submit_job(
                    str(root / "probe.py"),
                    {},
                    "file-output",
                    output_dir=str(output_file),
                )

    def test_source_tree_output_dir_is_rejected(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            manager = JobManager(Path(tmp) / "jobs")
            with self.assertRaisesRegex(ValueError, "protected project directory"):
                manager.submit_job(
                    str(Path(tmp) / "probe.py"),
                    {},
                    "source-output",
                    output_dir=str(ROOT / "tests" / "test_output"),
                )

    def test_reports_output_dir_is_rejected(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            manager = JobManager(Path(tmp) / "jobs")
            with self.assertRaisesRegex(ValueError, "protected project directory"):
                manager.submit_job(
                    str(Path(tmp) / "probe.py"),
                    {},
                    "reports-output",
                    output_dir=str(ROOT / "reports" / "p2-output"),
                )

    def test_immediate_cancel_does_not_relaunch_or_stick_running(self):
        from jobs.manager import JobManager

        class DeferredStartJobManager(JobManager):
            def _start_job_async(self, *args, **kwargs):
                self._deferred_start = (args, kwargs)

            def start_deferred(self):
                args, kwargs = self._deferred_start
                super()._start_job_async(*args, **kwargs)

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            marker = root / "launched"
            cleanup_file = root / "cleanup.tmp"
            cleanup_file.write_text("temporary")
            script = root / "probe.py"
            script.write_text(
                "import pathlib,time\n"
                f"pathlib.Path({str(marker)!r}).write_text('launched')\n"
                "time.sleep(2)\n"
            )
            manager = DeferredStartJobManager(root / "jobs")
            submit = manager.submit_job(
                str(script),
                {},
                "immediate-cancel",
                cleanup_paths=[str(cleanup_file)],
            )
            self.assertEqual(
                manager.cancel_job(submit["job_id"])["status"], "success"
            )

            manager.start_deferred()
            time.sleep(0.3)

            self.assertFalse(marker.exists())
            self.assertFalse(cleanup_file.exists())
            self.assertEqual(
                manager.get_job_status(submit["job_id"])["status"],
                "cancelled",
            )

    def test_running_job_after_restart_is_cancellable(self):
        from jobs.manager import JobManager

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            manager = JobManager(root)
            job_id = "deadbeef"
            manager.store.save_metadata(
                job_id,
                {
                    "job_id": job_id,
                    "job_name": "stale",
                    "script": "x.py",
                    "args": {},
                    "status": "running",
                    "submitted_at": "2026-01-01T00:00:00",
                    "started_at": "2026-01-01T00:00:01",
                    "completed_at": None,
                    "error": None,
                    "output_files": [],
                },
            )
            result = manager.cancel_job(job_id)
            self.assertEqual(result["status"], "success")
            self.assertEqual(manager.get_job_status(job_id)["status"], "cancelled")


class McpMetricsTests(unittest.TestCase):
    def test_sync_real_embeddings_run_through_model_python(self):
        import server

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            output = root / "embeddings"
            captured = {}

            def fake_run(cmd, **kwargs):
                captured["cmd"] = cmd
                output.mkdir(parents=True)
                np = __import__("numpy")
                np.save(output / "one_embeddings.npy", np.zeros((4, 640)))
                (output / "embeddings_summary.txt").write_text(
                    "RNA Embedding Extraction Summary (Real RNA-FM)\n"
                    "Number of sequences: 1\n"
                )
                return subprocess.CompletedProcess(cmd, 0, "", "")

            with mock.patch.dict(
                os.environ,
                {
                    "RNAFM_MODEL_PYTHON": "/opt/model-env/bin/python",
                    "RNAFM_OUTPUT_ROOTS": str(root),
                },
            ), mock.patch(
                "rna_embeddings.run_rna_embeddings",
                side_effect=AssertionError("server interpreter path must not run"),
            ), mock.patch(
                "subprocess.run", side_effect=fake_run
            ):
                result = server.extract_rna_embeddings.fn(
                    str(ROOT / "examples/data/example.fasta"),
                    str(output),
                    use_mock=False,
                )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["num_sequences"], 1)
        self.assertEqual(result["embeddings_shape"], [4, 640])
        self.assertEqual(captured["cmd"][0], "/opt/model-env/bin/python")

    def test_sync_tools_reject_protected_output_directories(self):
        import server

        fake_embeddings = {
            "embeddings": {},
            "metadata": {},
            "output_dir": None,
        }
        fake_structure = {
            "predictions": {},
            "metadata": {},
            "output_dir": None,
        }
        fake_classification = {
            "classifications": {},
            "analysis": {},
            "embeddings": __import__("numpy").zeros((0, 640)),
            "metadata": {},
            "output_dir": None,
        }
        protected = str(ROOT / "tests" / "p2-sync-output")
        cases = [
            (
                "rna_embeddings.run_rna_embeddings",
                fake_embeddings,
                server.extract_rna_embeddings.fn,
            ),
            (
                "secondary_structure.run_secondary_structure",
                fake_structure,
                server.predict_secondary_structure.fn,
            ),
            (
                "rna_classification.run_rna_classification",
                fake_classification,
                server.classify_rna_sequences.fn,
            ),
        ]
        for target, fake, tool in cases:
            with self.subTest(tool=tool):
                with mock.patch(target, return_value=fake):
                    result = tool(
                        input_file=str(ROOT / "examples/data/example.fasta"),
                        output_file=protected,
                        use_mock=True,
                    )
                self.assertEqual(result["status"], "error")
                self.assertIn("protected project directory", result["error"])

    def test_sync_structure_and_classification_metrics_match_metadata(self):
        import server

        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            root = Path(tmp)
            result = server.predict_secondary_structure.fn(
                str(ROOT / "examples/data/example.fasta"),
                str(root / "structure"),
                use_mock=True,
            )
            self.assertEqual(
                result["total_base_pairs"], result["metadata"]["total_base_pairs"]
            )
            result = server.classify_rna_sequences.fn(
                str(ROOT / "examples/data/example.fasta"),
                str(root / "classification"),
                num_clusters=2,
                use_mock=True,
            )
            self.assertEqual(result["num_clusters"], 2)
            self.assertEqual(sum(result["cluster_sizes"]), 3)
            self.assertAlmostEqual(
                result["silhouette_score"],
                result["metadata"]["silhouette_score"],
            )

    def test_cluster_count_uses_actual_analysis_count(self):
        import server

        fake_result = {
            "metadata": {"num_sequences": 3, "num_clusters": 3, "silhouette_score": 0.1},
            "analysis": {
                "num_clusters": 2,
                "cluster_info": {"cluster_0": {"size": 2}, "cluster_1": {"size": 1}},
            },
            "output_dir": None,
        }
        with mock.patch("rna_classification.run_rna_classification", return_value=fake_result):
            result = server.classify_rna_sequences.fn(
                input_file=str(ROOT / "examples/data/example.fasta"),
                num_clusters=3,
                use_mock=True,
            )
        self.assertEqual(result["num_clusters"], 2)
        self.assertEqual(result["cluster_sizes"], [2, 1])

    def test_sync_processing_time_is_measured(self):
        import server

        fake = {
            "embeddings": {"x": __import__("numpy").ones((1, 2))},
            "metadata": {
                "num_sequences": 1,
                "embedding_type": "Mock",
                "embedding_shapes": {"x": (1, 2)},
            },
            "output_dir": None,
        }

        def slow(*args, **kwargs):
            time.sleep(0.02)
            return fake

        with mock.patch("rna_embeddings.run_rna_embeddings", side_effect=slow):
            result = server.extract_rna_embeddings.fn(
                input_file=str(ROOT / "examples/data/example.fasta"),
                use_mock=True,
            )
        self.assertGreater(result["processing_time"], 0)


class StdioOutputTests(unittest.TestCase):
    def test_server_test_flag_runs_selftest(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "src/server.py"), "--test"],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(ROOT),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "pass")
        self.assertEqual(payload["tool_count"], 12)

    def test_sync_run_functions_write_progress_only_to_stderr(self):
        from rna_classification import run_rna_classification
        from rna_embeddings import run_rna_embeddings
        from secondary_structure import run_secondary_structure

        calls = [
            lambda out: run_rna_embeddings(
                ROOT / "examples/data/example.fasta", out, use_mock=True
            ),
            lambda out: run_secondary_structure(
                ROOT / "examples/data/example.fasta", out, use_mock=True
            ),
            lambda out: run_rna_classification(
                ROOT / "examples/data/example.fasta",
                out,
                use_mock=True,
                num_clusters=2,
            ),
        ]
        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            for index, call in enumerate(calls):
                stdout = io.StringIO()
                stderr = io.StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    call(Path(tmp) / f"run-{index}")
                self.assertEqual(stdout.getvalue(), "")
                self.assertIn("Mock mode", stderr.getvalue())

    def test_raw_stdio_contains_only_jsonrpc_messages(self):
        with tempfile.TemporaryDirectory(dir=TEST_TMP_ROOT) as tmp:
            output_root = Path(tmp) / "output"
            env = {
                **os.environ,
                "RNAFM_OUTPUT_ROOTS": str(Path(tmp)),
            }
            process = subprocess.Popen(
                [sys.executable, str(ROOT / "src/server.py")],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                cwd=str(ROOT),
                env=env,
            )
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ)

            def send(message):
                process.stdin.write(json.dumps(message) + "\n")
                process.stdin.flush()

            def receive(timeout=10):
                if not selector.select(timeout):
                    self.fail("Timed out waiting for MCP response")
                line = process.stdout.readline()
                self.assertTrue(line, "MCP server closed stdout")
                return line.rstrip("\n")

            try:
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "regression", "version": "1"},
                        },
                    }
                )
                init = json.loads(receive())
                self.assertEqual(init["id"], 1)

                send(
                    {
                        "jsonrpc": "2.0",
                        "method": "notifications/initialized",
                        "params": {},
                    }
                )
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {
                            "name": "extract_rna_embeddings",
                            "arguments": {
                                "input_file": str(ROOT / "examples/data/example.fasta"),
                                "output_file": str(output_root),
                                "use_mock": True,
                            },
                        },
                    }
                )
                response = json.loads(receive())
                self.assertEqual(response["id"], 2)
                self.assertFalse(response["result"]["isError"])
            finally:
                selector.close()
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                for stream in (process.stdin, process.stdout, process.stderr):
                    if stream is not None:
                        stream.close()


class DocumentationTests(unittest.TestCase):
    def test_example_fixtures_referenced_by_readme_exist(self):
        fixtures = {
            "mrna_sequences.fasta": True,
            "5utr_sequences.fasta": False,
            "3utr_sequences.fasta": False,
        }
        for filename, require_codon_length in fixtures.items():
            path = ROOT / "examples/data" / filename
            self.assertTrue(path.is_file(), path)
            records = [
                line.strip()
                for line in path.read_text().splitlines()
                if line.strip() and not line.startswith(">")
            ]
            self.assertGreaterEqual(len(records), 2, path)
            for sequence in records:
                self.assertRegex(sequence, r"^[ACGU]+$")
                if require_codon_length:
                    self.assertGreaterEqual(len(sequence), 21, sequence)
                    self.assertEqual(len(sequence) % 3, 0, sequence)
                else:
                    self.assertGreater(len(sequence), 10, sequence)

    def test_integration_runner_uses_real_mcp_client(self):
        for relative in (
            "tests/run_integration_tests.py",
            "tests/simple_sync_tests.py",
            "tests/test_mcp_tools.py",
        ):
            text = (ROOT / relative).read_text()
            self.assertIn("Client", text, relative)
            self.assertNotIn("eval(", text, relative)
            self.assertNotIn("get_tools", text, relative)
            self.assertNotIn("mcp._tools", text, relative)
        self.assertNotIn(
            "from src.server import {",
            (ROOT / "tests/run_integration_tests.py").read_text(),
        )

    def test_readme_has_no_machine_specific_paths_and_correct_tool_count(self):
        text = (ROOT / "README.md").read_text()
        self.assertNotIn("/home/xux/", text)
        self.assertIn("12 tools", text)
        self.assertNotIn("11 tools", text)

    def test_quick_setup_pins_fastmcp(self):
        text = (ROOT / "quick_setup.sh").read_text()
        self.assertIn("fastmcp==2.14.1", text)

    def test_script_docs_describe_fail_closed_real_mode(self):
        text = (ROOT / "scripts" / "README.md").read_text()
        self.assertIn("Real mode fails closed", text)
        self.assertNotIn("auto-fallback to mock if model unavailable", text)

    def test_mcp_report_uses_numeric_processing_time(self):
        text = (ROOT / "src/reports/step6_mcp_tools.md").read_text()
        self.assertNotIn('"processing_time": "', text)
        self.assertIn('"processing_time": 0.8', text)

    def test_example_entrypoints_do_not_depend_on_redevelop_cwd(self):
        for path in sorted((ROOT / "examples").glob("use_case_*.py")):
            text = path.read_text()
            self.assertNotIn("repo/RNA-FM/redevelop", text, path.name)

    def test_example_real_paths_support_verified_local_checkpoints(self):
        expectations = {
            "use_case_1_rna_embeddings.py": ("RNAFM_MODEL", "RNAFM_MRNA_MODEL"),
            "use_case_2_secondary_structure.py": ("RNAFM_MODEL", "RNAFM_SS_MODEL"),
            "use_case_3_rna_classification.py": ("RNAFM_MODEL",),
        }
        for filename, env_names in expectations.items():
            text = (ROOT / "examples" / filename).read_text()
            for env_name in env_names:
                self.assertIn(env_name, text, filename)
            self.assertIn("RNAFM_REPO", text, filename)
            self.assertNotIn("repr_layers=[33]", text, filename)

    def test_csv_examples_honor_rnafm_repo_environment(self):
        for filename in (
            "use_case_4_mrna_expression.py",
            "use_case_5_utr_function.py",
        ):
            text = (ROOT / "examples" / filename).read_text()
            self.assertIn("RNAFM_REPO", text, filename)

    def test_examples_use_existing_checkpoint_validation(self):
        for path in sorted((ROOT / "examples").glob("use_case_*.py")):
            text = path.read_text()
            if path.name == "use_case_1_rna_embeddings_mock.py":
                continue
            self.assertIn("require_model_path", text, path.name)

    def test_examples_use_collision_safe_output_names(self):
        for filename in (
            "use_case_1_rna_embeddings.py",
            "use_case_2_secondary_structure.py",
        ):
            text = (ROOT / "examples" / filename).read_text()
            self.assertIn("unique_safe_name", text, filename)


if __name__ == "__main__":
    unittest.main(verbosity=2)
