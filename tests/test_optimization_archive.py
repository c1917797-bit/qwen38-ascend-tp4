# SPDX-License-Identifier: Apache-2.0
"""Regression checks for the historical standalone and paired model measurements."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("archive", ROOT / "reports/optimization/verify.py")
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


class ArchiveTests(unittest.TestCase):
    def test_published_archive(self):
        archive.main()

    def test_reject_inconsistent_results(self):
        original = archive.rows
        for filename, field, value in (
            ("v19.csv", "unequal_bytes", "1"),
            ("v19.csv", "trial_p50_us", "999"),
            ("v19-integration.csv", "wins", "5"),
            ("v19-integration.csv", "token_mismatches_in_run", "1"),
            ("v19-integration.csv", "batch", "32"),
        ):
            def changed(path):
                records = original(path)
                if path.name == filename:
                    records[0][field] = value
                return records

            with self.subTest(field=field), patch.object(archive, "rows", changed):
                with self.assertRaises(ValueError):
                    archive.check_six("l2norm_fwd", "l2", 28)

    def test_missing_window(self):
        original = archive.load

        def changed(path):
            result = original(path)
            if path.name == "v19-msprof.json":
                case = next(iter(result["train1"]["cases"].values()))
                case["trial"]["samples_us"].pop()
            return result

        with patch.object(archive, "load", changed):
            with self.assertRaises(ValueError):
                archive.check_six("l2norm_fwd", "l2", 28)
