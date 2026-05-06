from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import MagicMock


def _ensure_botocore_exceptions_stub() -> None:
    """Allow importing model_pricing without a full boto3/botocore install."""
    if "botocore.exceptions" in sys.modules:
        return

    import types

    exc_mod = types.ModuleType("botocore.exceptions")

    class _ClientError(Exception):
        def __init__(
            self,
            error_response=None,
            operation_name=None,
        ):
            self.response = error_response or {}

    exc_mod.ClientError = _ClientError
    exc_mod.BotoCoreError = Exception
    exc_mod.NoCredentialsError = Exception

    botocore_pkg = types.ModuleType("botocore")
    sys.modules["botocore"] = botocore_pkg
    sys.modules["botocore.exceptions"] = exc_mod


_ensure_botocore_exceptions_stub()

if "boto3" not in sys.modules:
    sys.modules["boto3"] = MagicMock()


_MODULE_PATH = Path(__file__).resolve().parents[1] / "model_pricing.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("model_pricing", str(_MODULE_PATH))
    module = importlib.util.module_from_spec(spec)
    sys.modules["model_pricing"] = module
    spec.loader.exec_module(module)
    return module


model_pricing = _load_module()


CATALOG = [
    {
        "model_id": "amazon.nova-lite-v1:0",
        "model_name": "Nova Lite",
        "provider": "Amazon",
        "streaming": True,
    },
    {
        "model_id": "meta.llama4-scout-17b-instruct-v1:0",
        "model_name": "Llama 4 Scout 17B",
        "provider": "Meta",
        "streaming": False,
    },
    {
        "model_id": "mistral.ministral-3-3b-instruct",
        "model_name": "Ministral 3B 3.0",
        "provider": "Mistral AI",
        "streaming": True,
    },
]


PRICES = {
    "Nova Lite": {
        "input_per_1m": Decimal("0"),
        "output_per_1m": Decimal("0.24"),
    },
    "Llama 4 Scout 17B": {
        "input_per_1m": Decimal("0.17"),
        "output_per_1m": Decimal("0.66"),
    },
    "Ministral 3B 3.0": {
        "input_per_1m": Decimal("0.05"),
        "output_per_1m": Decimal("0.05"),
    },
    "Voxtral Mini 1.0": {
        "input_per_1m": Decimal("0.02"),
        "output_per_1m": Decimal("0.02"),
    },
    "Incomplete Model": {
        "input_per_1m": Decimal("0.01"),
    },
}


class PriceConversionTests(unittest.TestCase):
    def test_price_to_per_1m_converts_1k_tokens(self):
        self.assertEqual(
            model_pricing.price_to_per_1m("1K tokens", "0.0002"),
            Decimal("0.2000"),
        )

    def test_price_to_per_1m_keeps_1m_tokens(self):
        self.assertEqual(
            model_pricing.price_to_per_1m("1M tokens", "0.15"),
            Decimal("0.15"),
        )

    def test_price_to_per_1m_ignores_unknown_unit(self):
        self.assertIsNone(model_pricing.price_to_per_1m("requests", "0.15"))


class RowBuildTests(unittest.TestCase):
    def test_build_rows_matches_catalog_and_keeps_unmatched_pricing_rows(self):
        rows = model_pricing.build_rows(
            CATALOG,
            PRICES,
            input_mtok=Decimal("1"),
            output_mtok=Decimal("0.2"),
        )

        by_pricing = {row["pricing_model"]: row for row in rows}
        self.assertNotIn("Incomplete Model", by_pricing)
        self.assertTrue(by_pricing["Nova Lite"]["matched"])
        self.assertEqual(by_pricing["Nova Lite"]["provider"], "Amazon")
        self.assertEqual(by_pricing["Nova Lite"]["estimated_cost"], Decimal("0.048"))
        self.assertFalse(by_pricing["Voxtral Mini 1.0"]["matched"])
        self.assertEqual(by_pricing["Voxtral Mini 1.0"]["provider"], "")


class FilterAndSortTests(unittest.TestCase):
    def setUp(self):
        self.rows = model_pricing.build_rows(
            CATALOG,
            PRICES,
            input_mtok=Decimal("1"),
            output_mtok=Decimal("0.2"),
        )

    def test_filter_rows_by_provider(self):
        rows = model_pricing.filter_rows(self.rows, provider="amazon")
        self.assertEqual([row["pricing_model"] for row in rows], ["Nova Lite"])

    def test_filter_rows_by_model_query_searches_pricing_and_model_ids(self):
        rows = model_pricing.filter_rows(self.rows, model_query="ministral")
        self.assertEqual([row["pricing_model"] for row in rows], ["Ministral 3B 3.0"])

    def test_filter_rows_by_cost_bounds(self):
        rows = model_pricing.filter_rows(
            self.rows,
            min_estimated_cost=Decimal("0.049"),
            max_estimated_cost=Decimal("0.15"),
        )
        self.assertEqual([row["pricing_model"] for row in rows], ["Ministral 3B 3.0"])

    def test_filter_rows_can_exclude_unmatched_rows(self):
        rows = model_pricing.filter_rows(self.rows, include_unmatched=False)
        self.assertNotIn("Voxtral Mini 1.0", [row["pricing_model"] for row in rows])

    def test_sort_rows_by_output_price(self):
        rows = model_pricing.sort_rows(self.rows, "output")
        self.assertEqual(rows[0]["pricing_model"], "Voxtral Mini 1.0")
        self.assertEqual(rows[-1]["pricing_model"], "Llama 4 Scout 17B")


class TierReportTests(unittest.TestCase):
    def setUp(self):
        self.rows = model_pricing.sort_rows(
            model_pricing.build_rows(
                CATALOG,
                PRICES,
                input_mtok=Decimal("1"),
                output_mtok=Decimal("0.2"),
            ),
            "estimated",
        )

    def test_assign_cost_tier_uses_non_overlapping_thresholds(self):
        thresholds = (
            ("ultra-low", Decimal("0.05")),
            ("low", Decimal("0.15")),
        )

        self.assertEqual(
            model_pricing.assign_cost_tier(Decimal("0.048"), thresholds),
            "ultra-low",
        )
        self.assertEqual(
            model_pricing.assign_cost_tier(Decimal("0.06"), thresholds),
            "low",
        )
        self.assertIsNone(
            model_pricing.assign_cost_tier(Decimal("0.20"), thresholds)
        )

    def test_parse_tier_thresholds_sorts_by_cost(self):
        self.assertEqual(
            model_pricing.parse_tier_thresholds("low=0.15,ultra-low=0.05"),
            (("ultra-low", Decimal("0.05")), ("low", Decimal("0.15"))),
        )

    def test_render_markdown_report_includes_tiers_frontier_and_notes(self):
        report = model_pricing.render_markdown_report(
            self.rows,
            region="us-east-1",
            input_mtok=Decimal("1"),
            output_mtok=Decimal("0.2"),
            thresholds=(
                ("ultra-low", Decimal("0.05")),
                ("low", Decimal("0.15")),
                ("budget", Decimal("0.50")),
            ),
            per_tier_limit=2,
        )

        self.assertIn("# Bedrock Low-Cost Model Benchmark", report)
        self.assertIn("| ultra-low | <= $0.05 |", report)
        self.assertIn("Nova Lite", report)
        self.assertIn("Claude Opus 4.7", report)
        self.assertIn("Llama 4 Scout 17B Instruct", report)
        self.assertIn("Bedrock pricing rows did not match", report)


class FrontierConfigTests(unittest.TestCase):
    def test_default_frontier_config_serializes_decimal_prices_as_strings(self):
        config = model_pricing.default_frontier_config()

        self.assertEqual(config["schema_version"], 1)
        self.assertEqual(config["last_checked"], model_pricing.FRONTIER_LAST_CHECKED)
        self.assertIsInstance(config["models"][0]["input_per_1m"], str)
        self.assertIn("sources", config)

    def test_write_and_load_default_frontier_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "frontier_models.yaml"

            model_pricing.write_default_frontier_config(path)
            models, sources, last_checked = model_pricing.load_frontier_config(path)

            self.assertEqual(models, model_pricing.FRONTIER_MODELS)
            self.assertEqual(sources, model_pricing.FRONTIER_SOURCES)
            self.assertEqual(last_checked, model_pricing.FRONTIER_LAST_CHECKED)

    def test_write_default_frontier_config_requires_force_to_overwrite(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "frontier_models.yaml"

            model_pricing.write_default_frontier_config(path)
            with self.assertRaises(model_pricing.ModelPricingUserError):
                model_pricing.write_default_frontier_config(path)

            model_pricing.write_default_frontier_config(path, force=True)

    def test_write_default_frontier_config_parser_uses_default_path(self):
        args = model_pricing.make_parser().parse_args(
            ["--write-default-frontier-config"]
        )

        self.assertEqual(
            args.write_default_frontier_config,
            str(model_pricing.DEFAULT_FRONTIER_CONFIG_PATH),
        )

    def test_report_can_use_external_frontier_config(self):
        custom_models = (
            model_pricing.FrontierModel(
                provider="Test",
                model="Frontier Test",
                input_per_1m=Decimal("2"),
                output_per_1m=Decimal("4"),
                source="Test source",
                note="custom config",
            ),
        )
        rows = model_pricing.build_rows(
            CATALOG,
            PRICES,
            input_mtok=Decimal("1"),
            output_mtok=Decimal("0.2"),
        )

        report = model_pricing.render_markdown_report(
            rows,
            region="us-east-1",
            input_mtok=Decimal("1"),
            output_mtok=Decimal("0.2"),
            thresholds=(("low", Decimal("0.15")),),
            per_tier_limit=2,
            frontier_models=custom_models,
            frontier_sources={"Test source": "https://example.com"},
            frontier_last_checked="2030-01-01",
        )

        self.assertIn("Frontier Test", report)
        self.assertIn("2030-01-01", report)
        self.assertIn("https://example.com", report)
        self.assertNotIn("Claude Opus", report)


if __name__ == "__main__":
    unittest.main()
