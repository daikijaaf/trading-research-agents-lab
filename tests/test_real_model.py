import json
import tempfile
import unittest
from pathlib import Path

from trading_agents_lab.config import load_config
from trading_agents_lab.real_model import (
    estimate_cost, facts_block, parse_stance_score, run_real)

ROOT = Path(__file__).resolve().parent.parent


class TestParseStanceScore(unittest.TestCase):
    def test_parses_last_score(self):
        text = "case...\nSTANCE_SCORE: 3\nmore\nSTANCE_SCORE: -2.5"
        self.assertEqual(parse_stance_score(text), -2.5)

    def test_clamps_to_range(self):
        self.assertEqual(parse_stance_score("STANCE_SCORE: 9"), 5.0)
        self.assertEqual(parse_stance_score("STANCE_SCORE: -9"), -5.0)

    def test_missing_score_is_none(self):
        self.assertIsNone(parse_stance_score("no score here"))


class TestCostEstimate(unittest.TestCase):
    def test_cost_math(self):
        usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
        self.assertAlmostEqual(estimate_cost(usage), 1.00 + 5.00)


class TestRunRealWithFakeCaller(unittest.TestCase):
    def test_records_written_and_scores_parsed(self):
        def fake_caller(prompt, max_tokens, label):
            side = "bull" if label.endswith("bull") else "bear"
            score = "2.5" if side == "bull" else "-1.5"
            return {
                "text": f"Fake {side} case.\nSTANCE_SCORE: {score}",
                "usage": {"input_tokens": 500, "output_tokens": 120},
                "model": "claude-haiku-4-5-20251001",
                "http_status": 200,
            }

        cfg = load_config(ROOT / "config.json",
                          {"universe": ["ACME"],
                           "real_model": {"enabled": True}})
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            # A minimal root with the data layout run_real loads from;
            # artifacts then land in the temp dir, not in results/.
            (tmp_root / "data" / "prices").mkdir(parents=True)
            (tmp_root / "data" / "prices" / "ACME.csv").write_bytes(
                (ROOT / "data" / "prices" / "ACME.csv").read_bytes())
            (tmp_root / "data" / "headlines.json").write_bytes(
                (ROOT / "data" / "headlines.json").read_bytes())
            summary = run_real(tmp_root, cfg, caller=fake_caller)
            on_disk = json.loads(
                (tmp_root / "results" / "real_model" / "summary.json")
                .read_text(encoding="utf-8"))
        self.assertEqual(summary["calls"], 2)
        record = summary["records"][0]
        self.assertEqual(record["sides"]["bull"]["stance_score"], 2.5)
        self.assertEqual(record["sides"]["bear"]["stance_score"], -1.5)
        self.assertIn("deterministic_committee", record)
        self.assertGreater(summary["total_estimated_cost_usd"], 0)
        self.assertEqual(on_disk["calls"], 2)


if __name__ == "__main__":
    unittest.main()
