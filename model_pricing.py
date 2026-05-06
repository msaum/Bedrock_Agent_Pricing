#!/usr/bin/env python3

"""
Bedrock on-demand text model pricing explorer and report generator.

This module pulls:
- **Active Bedrock text foundation models** for a target region (Bedrock `ListFoundationModels`)
- **On-demand inference token pricing** for the same region (AWS Pricing `GetProducts`)

It then:
- matches pricing rows to catalog models (best-effort fuzzy match),
- computes a blended request estimate from an input/output token mix, and
- renders either a compact "cheap models" table or a Markdown benchmark report.

Primary entrypoint: `main()`.

Logging is optional: use `-v` / `-vv` or `--log-level` for diagnostics; expected
operator-facing failures use `ModelPricingUserError` with a short hint.
"""

from __future__ import annotations

import argparse
import boto3
import json
import logging
import re
import sys
import yaml
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable


LOG = logging.getLogger(__name__)


class ModelPricingUserError(Exception):
    """Error with a short plain-English message and an optional fix hint."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


FRONTIER_CONFIG_SCHEMA_VERSION = 1
DEFAULT_FRONTIER_CONFIG_PATH = Path(__file__).with_name("frontier_models.yaml")
DEFAULT_TIER_THRESHOLDS = (
    ("ultra-low", Decimal("0.05")),
    ("low", Decimal("0.15")),
    ("budget", Decimal("0.50")),
    ("value", Decimal("1.00")),
)

FRONTIER_LAST_CHECKED = "2026-05-06"
FRONTIER_SOURCES = {
    "Anthropic": "https://platform.claude.com/docs/en/about-claude/pricing",
    "Anthropic models": "https://platform.claude.com/docs/en/about-claude/models/overview",
    "OpenAI": "https://developers.openai.com/api/docs/pricing",
    "Google": "https://ai.google.dev/gemini-api/docs/pricing",
    "Meta": "https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards-meta.html",
}


def configure_logging(verbose_count: int, log_level: str | None) -> None:
    """Configure root logging for CLI runs (idempotent per process).

    Default is WARNING. ``-v`` selects INFO; ``-vv`` selects DEBUG unless
    ``--log-level`` overrides.
    """
    if log_level:
        level = getattr(logging, log_level.upper(), logging.WARNING)
    elif verbose_count >= 2:
        level = logging.DEBUG
    elif verbose_count >= 1:
        level = logging.INFO
    else:
        level = logging.WARNING

    logging.basicConfig(
        level=level,
        format="%(levelname)s %(name)s: %(message)s",
        force=True,
    )


def _client_error_plain(exc: ClientError, context: str) -> tuple[str, str]:
    """Turn a boto ``ClientError`` into (message, hint) for operators."""
    err = exc.response.get("Error", {}) if isinstance(exc.response, dict) else {}
    code = err.get("Code") or "UnknownServiceError"
    msg = err.get("Message") or str(exc)

    if code in ("AccessDeniedException", "AccessDenied"):
        return (
            f"{context}: AWS denied access ({code}). {msg}",
            "Attach IAM permissions for this API (see README). Confirm you use the intended AWS profile or role.",
        )
    if code in ("UnauthorizedOperation",):
        return (
            f"{context}: not authorized ({code}). {msg}",
            "Your credentials lack permission for this call; update the IAM policy or switch accounts.",
        )
    if code in ("ExpiredTokenException", "ExpiredToken",):
        return (
            f"{context}: credentials expired ({code}).",
            "Refresh SSO (`aws sso login`), rotate keys, or renew assumed-role credentials.",
        )
    if code in ("InvalidSignatureException", "SignatureDoesNotMatch",):
        return (
            f"{context}: request signature invalid ({code}).",
            "Check clock skew, key correctness, and that profile/region match your intent.",
        )
    if code in ("ValidationException", "InvalidParameterValue"):
        return (
            f"{context}: invalid parameter ({code}). {msg}",
            "Verify --region is a valid Bedrock/pricing region and CLI arguments.",
        )
    if code in ("ThrottlingException", "TooManyRequestsException", "RequestLimitExceeded"):
        return (
            f"{context}: rate limited ({code}).",
            "Retry after a short wait or spread requests across time.",
        )
    return (
        f"{context}: AWS returned an error ({code}). {msg}",
        "See AWS CloudTrail or retry; use `-vv` for more boto logs.",
    )


def _boto_plain(exc: BotoCoreError, context: str) -> tuple[str, str]:
    """Turn generic boto ``BotoCoreError`` into (message, hint)."""
    msg = str(exc)
    lowered = msg.lower()
    if "could not connect" in lowered or "connection refused" in lowered:
        return (
            f"{context}: network connection failed. {msg}",
            "Check VPN, firewall, proxy settings, and outbound HTTPS access.",
        )
    if "endpoint" in lowered and "invalid" in lowered:
        return (
            f"{context}: endpoint configuration problem. {msg}",
            "Verify region names and AWS SDK configuration (AWS_ENDPOINT_URL overrides).",
        )
    return (
        f"{context}: AWS SDK error. {msg}",
        "Verify credentials, region, and network; run with `-vv` for DEBUG logs.",
    )


@dataclass(frozen=True)
class FrontierModel:
    """Static frontier pricing baseline entry used by report mode.

    The report compares low-cost Bedrock tiers to a set of provider "frontier"
    models. Prices may be hardcoded (e.g., Anthropic/OpenAI/Google) or resolved
    from Bedrock pricing when a provider does not have a single canonical
    hosted-API price (e.g., Meta open-weight models).
    """

    provider: str
    model: str
    input_per_1m: Decimal | None
    output_per_1m: Decimal | None
    source: str
    pricing_model_query: str | None = None
    note: str = ""


FRONTIER_MODELS = (
    FrontierModel(
        "Anthropic",
        "Claude Opus 4.7",
        Decimal("5"),
        Decimal("25"),
        "Anthropic",
    ),
    FrontierModel(
        "Anthropic",
        "Claude Sonnet 4.6",
        Decimal("3"),
        Decimal("15"),
        "Anthropic",
    ),
    FrontierModel(
        "Anthropic",
        "Claude Haiku 4.5",
        Decimal("1"),
        Decimal("5"),
        "Anthropic",
    ),
    FrontierModel(
        "OpenAI",
        "gpt-5.5",
        Decimal("5"),
        Decimal("30"),
        "OpenAI",
        note="short-context standard pricing",
    ),
    FrontierModel(
        "OpenAI",
        "gpt-5.5-pro",
        Decimal("30"),
        Decimal("180"),
        "OpenAI",
        note="short-context standard pricing",
    ),
    FrontierModel(
        "OpenAI",
        "gpt-5.4",
        Decimal("2.50"),
        Decimal("15"),
        "OpenAI",
        note="short-context standard pricing",
    ),
    FrontierModel(
        "OpenAI",
        "gpt-5.4-mini",
        Decimal("0.75"),
        Decimal("4.50"),
        "OpenAI",
        note="short-context standard pricing",
    ),
    FrontierModel(
        "Google",
        "gemini-3.1-pro-preview",
        Decimal("2"),
        Decimal("12"),
        "Google",
        note="standard pricing, prompts <= 200k tokens",
    ),
    FrontierModel(
        "Google",
        "gemini-3-flash-preview",
        Decimal("0.50"),
        Decimal("3"),
        "Google",
        note="standard text pricing",
    ),
    FrontierModel(
        "Google",
        "gemini-3.1-flash-lite-preview",
        Decimal("0.25"),
        Decimal("1.50"),
        "Google",
        note="standard text pricing",
    ),
    FrontierModel(
        "Meta",
        "Llama 4 Maverick 17B Instruct",
        None,
        None,
        "Meta",
        pricing_model_query="Llama 4 Maverick",
        note="resolved from the Bedrock pricing catalog for the selected region",
    ),
    FrontierModel(
        "Meta",
        "Llama 4 Scout 17B Instruct",
        None,
        None,
        "Meta",
        pricing_model_query="Llama 4 Scout",
        note="resolved from the Bedrock pricing catalog for the selected region",
    ),
    FrontierModel(
        "Meta",
        "Llama 3.3 70B Instruct",
        None,
        None,
        "Meta",
        pricing_model_query="Llama 3.3 70B",
        note="resolved from the Bedrock pricing catalog for the selected region",
    ),
)


def frontier_model_to_config(model: FrontierModel) -> dict:
    """Convert a `FrontierModel` into a YAML-serializable config dict.

    Decimal values are stored as strings to avoid YAML float formatting and to
    preserve exact decimal semantics when round-tripping.
    """
    data = {
        "provider": model.provider,
        "model": model.model,
        "input_per_1m": (
            str(model.input_per_1m) if model.input_per_1m is not None else None
        ),
        "output_per_1m": (
            str(model.output_per_1m) if model.output_per_1m is not None else None
        ),
        "source": model.source,
    }
    if model.pricing_model_query:
        data["pricing_model_query"] = model.pricing_model_query
    if model.note:
        data["note"] = model.note
    return data


def default_frontier_config() -> dict:
    """Return the default frontier config document as a mapping."""
    return {
        "schema_version": FRONTIER_CONFIG_SCHEMA_VERSION,
        "last_checked": FRONTIER_LAST_CHECKED,
        "sources": dict(FRONTIER_SOURCES),
        "models": [frontier_model_to_config(model) for model in FRONTIER_MODELS],
    }


def frontier_model_from_config(data: dict) -> FrontierModel:
    """Parse a frontier model entry from the external YAML config."""
    required = ("provider", "model", "source")
    missing = [field for field in required if not data.get(field)]
    if missing:
        raise ValueError(f"frontier model entry missing required fields: {missing}")

    return FrontierModel(
        provider=str(data["provider"]),
        model=str(data["model"]),
        input_per_1m=optional_decimal(data.get("input_per_1m")),
        output_per_1m=optional_decimal(data.get("output_per_1m")),
        source=str(data["source"]),
        pricing_model_query=(
            str(data["pricing_model_query"])
            if data.get("pricing_model_query") is not None
            else None
        ),
        note=str(data.get("note", "")),
    )


def load_frontier_config(
    path: str | Path | None,
) -> tuple[tuple[FrontierModel, ...], dict, str]:
    """Load frontier benchmark models from YAML, or fall back to built-ins.

    Returns a tuple of:
    - `frontier_models`: tuple[`FrontierModel`, ...]
    - `frontier_sources`: dict of provider/source name -> URL
    - `frontier_last_checked`: string date/label
    """
    if not path:
        LOG.debug("Using built-in frontier benchmark models (--frontier-config not set)")
        return FRONTIER_MODELS, dict(FRONTIER_SOURCES), FRONTIER_LAST_CHECKED

    cfg_path = Path(path)
    LOG.debug("Loading frontier config from %s", cfg_path)

    try:
        text = cfg_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise ModelPricingUserError(
            f"Frontier config file was not found: {cfg_path}",
            "Create one with --write-default-frontier-config or fix --frontier-config.",
        ) from exc
    except PermissionError as exc:
        raise ModelPricingUserError(
            f"Permission denied reading frontier config: {cfg_path}",
            "Adjust file permissions or run from a user that can read this path.",
        ) from exc
    except OSError as exc:
        raise ModelPricingUserError(
            f"Could not read frontier config {cfg_path}: {exc}",
            "Verify the path is reachable (mounted disk, correct spelling).",
        ) from exc

    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ModelPricingUserError(
            f"The frontier config file is not valid YAML: {cfg_path}",
            "Fix indentation or quoting; validate with a YAML linter.",
        ) from exc

    if raw is None:
        raw = {}

    if not isinstance(raw, dict):
        raise ModelPricingUserError(
            f"Frontier config must be a YAML mapping (object), not {type(raw).__name__}.",
            "Top level should look like: schema_version, last_checked, sources, models.",
        )

    schema_version = raw.get("schema_version")
    if schema_version != FRONTIER_CONFIG_SCHEMA_VERSION:
        raise ModelPricingUserError(
            "Unsupported frontier config schema_version "
            f"{schema_version!r}; expected {FRONTIER_CONFIG_SCHEMA_VERSION}.",
            "Regenerate the file with --write-default-frontier-config or bump schema carefully.",
        )

    models = raw.get("models")
    if not isinstance(models, list) or not models:
        raise ModelPricingUserError(
            "Frontier config must include a non-empty `models` list.",
            "Add at least one model entry or regenerate defaults.",
        )

    sources = raw.get("sources") or {}
    if not isinstance(sources, dict):
        raise ModelPricingUserError(
            "`sources` in frontier config must be a mapping (dictionary).",
            "Use provider/source names as keys and documentation URLs as values.",
        )

    parsed: list[FrontierModel] = []
    for index, entry in enumerate(models):
        if not isinstance(entry, dict):
            raise ModelPricingUserError(
                f"Frontier config models[{index}] must be a mapping, "
                f"not {type(entry).__name__}.",
                "See README YAML example for the expected shape.",
            )
        try:
            parsed.append(frontier_model_from_config(entry))
        except ValueError as exc:
            raise ModelPricingUserError(
                f"Invalid frontier model at models[{index}]: {exc}",
                "Check provider, model, source, and numeric fields (quote decimals in YAML).",
            ) from exc

    last_checked = str(raw.get("last_checked") or "unknown")
    LOG.info(
        "Loaded %d frontier models from %s (last_checked=%s)",
        len(parsed),
        cfg_path,
        last_checked,
    )
    return (
        tuple(parsed),
        {str(key): str(value) for key, value in sources.items()},
        last_checked,
    )


def write_default_frontier_config(path: str | Path, force: bool = False) -> None:
    """Write the built-in frontier model config YAML to `path`.

    By default this is a safe operation and refuses to overwrite an existing
    file unless `force=True`.
    """
    destination = Path(path)
    if destination.exists() and not force:
        raise ModelPricingUserError(
            f"The output file already exists and would be overwritten: {destination}",
            "Pass --force to overwrite, or choose a different path.",
        )

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ModelPricingUserError(
            f"Could not create parent directory for {destination}: {exc}",
            "Check path spelling and permissions on the parent folder.",
        ) from exc

    try:
        with destination.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                default_frontier_config(),
                handle,
                sort_keys=False,
                allow_unicode=False,
            )
    except PermissionError as exc:
        raise ModelPricingUserError(
            f"Permission denied writing frontier config: {destination}",
            "Pick a writable path or adjust permissions.",
        ) from exc
    except OSError as exc:
        raise ModelPricingUserError(
            f"Could not write frontier config {destination}: {exc}",
            "Check disk space and whether another process locked the file.",
        ) from exc

    LOG.info("Wrote default frontier config to %s", destination)


def norm(value: str) -> str:
    """Normalize strings for loose matching (lowercase alnum only)."""
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def price_to_per_1m(unit: str, usd: str) -> Decimal | None:
    """Convert AWS Pricing token units to a per-1M-token `Decimal`.

    Bedrock token prices are typically published as `$ per 1K tokens` or
    `$ per 1M tokens`.
    """
    try:
        price = Decimal(usd)
    except InvalidOperation:
        LOG.debug("Skipping non-numeric USD %r for unit %r", usd, unit)
        return None

    if unit == "1K tokens":
        return price * Decimal(1000)

    if unit == "1M tokens":
        return price

    return None


def decimal_arg(value: str) -> Decimal:
    """Argparse helper that parses a decimal value with good error messages."""
    try:
        return Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(
            f"{value!r} is not a valid decimal number. "
            "Use digits and at most one decimal point (examples: 1, 0.2, 2.50)."
        ) from exc


def optional_decimal(value: object) -> Decimal | None:
    """Parse an optional decimal (None stays None), raising `ValueError` on bad input."""
    if value is None:
        return None
    try:
        return Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(
            f"{value!r} is not a valid decimal number; use digits and one decimal point "
            "or quoted strings in YAML."
        ) from exc


def get_on_demand_text_models(region: str) -> list[dict]:
    """Return active on-demand TEXT Bedrock model summaries for `region`."""
    LOG.debug("Creating Bedrock client for region=%s", region)
    try:
        bedrock = boto3.client("bedrock", region_name=region)
    except (ValueError, BotoCoreError) as exc:
        raise ModelPricingUserError(
            f"Could not create a Bedrock client for region {region!r}: {exc}",
            "Use a valid AWS region where Bedrock is available; check ~/.aws/config.",
        ) from exc

    try:
        LOG.debug("Calling ListFoundationModels (TEXT, ON_DEMAND)")
        response = bedrock.list_foundation_models(
            byOutputModality="TEXT",
            byInferenceType="ON_DEMAND",
        )
    except NoCredentialsError as exc:
        raise ModelPricingUserError(
            "No AWS credentials were found.",
            "Run `aws configure`, set AWS_PROFILE, run `aws sso login`, or use an IAM role.",
        ) from exc
    except ClientError as exc:
        msg, hint = _client_error_plain(
            exc,
            f"Bedrock ListFoundationModels in {region!r}",
        )
        raise ModelPricingUserError(msg, hint) from exc
    except BotoCoreError as exc:
        msg, hint = _boto_plain(
            exc,
            f"Bedrock ListFoundationModels in {region!r}",
        )
        raise ModelPricingUserError(msg, hint) from exc

    models = []
    for model in response.get("modelSummaries", []):
        if model.get("modelLifecycle", {}).get("status") != "ACTIVE":
            continue

        models.append(
            {
                "model_id": model.get("modelId"),
                "model_name": model.get("modelName"),
                "provider": model.get("providerName"),
                "streaming": model.get("responseStreamingSupported"),
                "input_modalities": model.get("inputModalities", []),
                "output_modalities": model.get("outputModalities", []),
            }
        )

    LOG.info("Found %d active on-demand TEXT catalog models in %s", len(models), region)
    return models


def get_bedrock_token_prices(region: str) -> dict:
    """Fetch Bedrock on-demand inference token pricing for `region`.

    Notes:
    - The AWS Pricing API is only available in a subset of regions; `us-east-1`
      is used for the API endpoint.
    - The returned pricing is filtered by `regionCode=<target region>` and
      `feature=On-demand Inference`.
    - Some pricing products publish multiple dimensions; this keeps the lowest
      price per token kind (input/output) for each pricing model name.
    """
    LOG.debug(
        "Querying AWS Pricing API (endpoint us-east-1) for Bedrock on-demand "
        "prices in regionCode=%s",
        region,
    )
    try:
        pricing = boto3.client("pricing", region_name="us-east-1")
    except (ValueError, BotoCoreError) as exc:
        raise ModelPricingUserError(
            f"Could not create AWS Pricing API client: {exc}",
            "Pricing API must be reachable (HTTPS); confirm network and region configuration.",
        ) from exc

    try:
        paginator = pricing.get_paginator("get_products")
        pages = paginator.paginate(
            ServiceCode="AmazonBedrock",
            Filters=[
                {"Type": "TERM_MATCH", "Field": "regionCode", "Value": region},
                {
                    "Type": "TERM_MATCH",
                    "Field": "feature",
                    "Value": "On-demand Inference",
                },
            ],
        )
    except NoCredentialsError as exc:
        raise ModelPricingUserError(
            "No AWS credentials were found.",
            "Run `aws configure`, set AWS_PROFILE, run `aws sso login`, or use an IAM role.",
        ) from exc
    except ClientError as exc:
        msg, hint = _client_error_plain(
            exc,
            "AWS Pricing GetProducts (AmazonBedrock)",
        )
        raise ModelPricingUserError(msg, hint) from exc
    except BotoCoreError as exc:
        msg, hint = _boto_plain(exc, "AWS Pricing GetProducts paginator setup")
        raise ModelPricingUserError(msg, hint) from exc

    prices = defaultdict(dict)
    skipped_bad_rows = 0

    try:
        for page in pages:
            for raw in page.get("PriceList", []):
                try:
                    item = json.loads(raw)
                except (json.JSONDecodeError, TypeError) as exc:
                    skipped_bad_rows += 1
                    LOG.warning("Skipping malformed pricing PriceList entry: %s", exc)
                    continue

                attrs = item.get("product", {}).get("attributes", {})

                model_name = (
                    attrs.get("model")
                    or attrs.get("titanModel")
                    or attrs.get("modelType")
                    or attrs.get("usagetype")
                    or "Unknown"
                )

                terms = item.get("terms", {}).get("OnDemand", {})
                for term in terms.values():
                    for dim in term.get("priceDimensions", {}).values():
                        unit = dim.get("unit")
                        usd = dim.get("pricePerUnit", {}).get("USD")
                        if not usd:
                            continue

                        price_per_1m = price_to_per_1m(unit, usd)
                        if price_per_1m is None:
                            continue

                        haystack = " ".join(
                            [
                                str(attrs.get("inferenceType", "")),
                                str(attrs.get("usagetype", "")),
                                str(dim.get("description", "")),
                            ]
                        ).lower()

                        if "input" in haystack:
                            kind = "input_per_1m"
                        elif "output" in haystack:
                            kind = "output_per_1m"
                        else:
                            continue

                        current = prices[model_name].get(kind)
                        if current is None or price_per_1m < current:
                            prices[model_name][kind] = price_per_1m
    except NoCredentialsError as exc:
        raise ModelPricingUserError(
            "No AWS credentials were found.",
            "Run `aws configure`, set AWS_PROFILE, run `aws sso login`, or use an IAM role.",
        ) from exc
    except ClientError as exc:
        msg, hint = _client_error_plain(
            exc,
            f"AWS Pricing GetProducts while fetching region {region!r}",
        )
        raise ModelPricingUserError(msg, hint) from exc
    except BotoCoreError as exc:
        msg, hint = _boto_plain(
            exc,
            f"AWS Pricing GetProducts pagination for region {region!r}",
        )
        raise ModelPricingUserError(msg, hint) from exc

    result = dict(prices)
    LOG.info(
        "Parsed %d pricing model keys for %s (skipped %d malformed rows)",
        len(result),
        region,
        skipped_bad_rows,
    )
    return result


def best_catalog_match(price_model_name: str, catalog: list[dict]) -> dict | None:
    """Best-effort match a pricing model name to a Bedrock catalog model.

    This is intentionally fuzzy because AWS Pricing "model" strings do not
    always match Bedrock catalog `modelName`/`modelId` exactly.
    """
    pn = norm(price_model_name)

    for model in catalog:
        mn = norm(model["model_name"])
        mid = norm(model["model_id"])

        if mn and (mn in pn or pn in mn):
            return model

        # Match the pricing model string against the catalog's modelId.
        # (Do NOT compare model_name against model_id — that would always match
        # and incorrectly return the first catalog entry for every row.)
        if mid and (mid in pn or pn in mid):
            return model

    return None


def build_rows(
    catalog: list[dict],
    prices: dict,
    input_mtok: Decimal,
    output_mtok: Decimal,
) -> list[dict]:
    """Build enriched display rows from raw pricing + catalog data.

    Each row includes:
    - matched catalog metadata (when available),
    - `input_per_1m` / `output_per_1m`,
    - `estimated_cost` based on the input/output token mix.
    """
    rows = []

    for price_model_name, price in prices.items():
        input_price = price.get("input_per_1m")
        output_price = price.get("output_per_1m")

        if input_price is None or output_price is None:
            continue

        match = best_catalog_match(price_model_name, catalog)
        estimated = (input_mtok * input_price) + (output_mtok * output_price)

        rows.append(
            {
                "estimated_cost": estimated,
                "pricing_model": price_model_name,
                "model_id": match["model_id"] if match else "",
                "model_name": match["model_name"] if match else "",
                "provider": match["provider"] if match else "",
                "input_per_1m": input_price,
                "output_per_1m": output_price,
                "streaming": match["streaming"] if match else "",
                "matched": bool(match),
            }
        )

    return rows


def row_matches_query(row: dict, query: str) -> bool:
    """Return True when `query` matches any searchable row field."""
    needle = norm(query)
    return any(
        needle in norm(str(row.get(field, "")))
        for field in ("pricing_model", "model_id", "model_name", "provider")
    )


def filter_rows(
    rows: Iterable[dict],
    provider: str | None = None,
    model_query: str | None = None,
    max_input_price: Decimal | None = None,
    max_output_price: Decimal | None = None,
    max_estimated_cost: Decimal | None = None,
    min_estimated_cost: Decimal | None = None,
    include_unmatched: bool = True,
) -> list[dict]:
    """Filter pricing rows based on provider/model query and cost constraints."""
    filtered = []
    provider_norm = norm(provider or "")

    for row in rows:
        if not include_unmatched and not row.get("matched"):
            continue
        if provider_norm and provider_norm not in norm(row.get("provider", "")):
            continue
        if model_query and not row_matches_query(row, model_query):
            continue
        if max_input_price is not None and row["input_per_1m"] > max_input_price:
            continue
        if max_output_price is not None and row["output_per_1m"] > max_output_price:
            continue
        if (
            max_estimated_cost is not None
            and row["estimated_cost"] > max_estimated_cost
        ):
            continue
        if (
            min_estimated_cost is not None
            and row["estimated_cost"] < min_estimated_cost
        ):
            continue

        filtered.append(row)

    return filtered


def sort_rows(rows: list[dict], sort_by: str) -> list[dict]:
    """Sort rows by the selected key (estimated/input/output/provider)."""
    sort_keys = {
        "estimated": lambda r: (r["estimated_cost"], r["provider"], r["pricing_model"]),
        "input": lambda r: (r["input_per_1m"], r["estimated_cost"], r["pricing_model"]),
        "output": lambda r: (r["output_per_1m"], r["estimated_cost"], r["pricing_model"]),
        "provider": lambda r: (r["provider"], r["estimated_cost"], r["pricing_model"]),
    }
    return sorted(rows, key=sort_keys[sort_by])


def render_cheap_table(
    rows: list[dict],
    region: str,
    input_mtok: Decimal,
    output_mtok: Decimal,
    limit: int,
) -> str:
    """Render a compact plain-text pricing table for cheap-model exploration."""
    lines = [
        (
            f"Region: {region} | Cost estimate: "
            f"{input_mtok}M input + {output_mtok}M output tokens"
        ),
        "",
        (
            f"{'Est $':>10}  {'Input $/1M':>12}  {'Output $/1M':>13}  "
            f"{'Provider':<14}  {'Model ID':<45}  Pricing model"
        ),
        "-" * 120,
    ]

    for row in rows[:limit]:
        lines.append(
            f"{row['estimated_cost']:>10.6f}  "
            f"{row['input_per_1m']:>12.6f}  "
            f"{row['output_per_1m']:>13.6f}  "
            f"{row['provider']:<14}  "
            f"{row['model_id']:<45}  "
            f"{row['pricing_model']}"
        )

    return "\n".join(lines)


def parse_tier_thresholds(value: str | None) -> tuple[tuple[str, Decimal], ...]:
    """Parse `--tier-thresholds` input into sorted `(tier, threshold)` tuples."""
    if not value:
        return DEFAULT_TIER_THRESHOLDS

    tiers = []
    for raw_part in value.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "=" not in part:
            raise argparse.ArgumentTypeError(
                "Tier thresholds must look like name=value pairs "
                "(example: ultra-low=0.05,low=0.15)."
            )
        name, raw_threshold = part.split("=", 1)
        name = name.strip()
        if not name:
            raise argparse.ArgumentTypeError(
                "Tier names cannot be empty. Use ultra-low=0.05 style pairs."
            )
        threshold = decimal_arg(raw_threshold.strip())
        tiers.append((name, threshold))

    if not tiers:
        raise argparse.ArgumentTypeError(
            "Provide at least one tier threshold, e.g. ultra-low=0.05,low=0.15."
        )

    return tuple(sorted(tiers, key=lambda item: item[1]))


def assign_cost_tier(
    estimated_cost: Decimal,
    thresholds: tuple[tuple[str, Decimal], ...],
) -> str | None:
    """Return the first tier name whose `(previous, threshold]` range contains the cost."""
    previous = Decimal("-Infinity")
    for name, threshold in thresholds:
        if previous < estimated_cost <= threshold:
            return name
        previous = threshold
    return None


def rows_by_tier(
    rows: Iterable[dict],
    thresholds: tuple[tuple[str, Decimal], ...],
) -> dict[str, list[dict]]:
    """Group rows into cost tiers and sort each tier ascending by estimate."""
    grouped = {name: [] for name, _ in thresholds}
    for row in rows:
        tier = assign_cost_tier(row["estimated_cost"], thresholds)
        if tier:
            grouped[tier].append(row)

    for tier_rows in grouped.values():
        tier_rows.sort(key=lambda r: r["estimated_cost"])

    return grouped


def resolve_frontier_models(
    rows: Iterable[dict],
    input_mtok: Decimal,
    output_mtok: Decimal,
    frontier_models: Iterable[FrontierModel],
) -> list[dict]:
    """Resolve frontier benchmark rows, optionally deriving prices from Bedrock pricing.

    For entries that specify `pricing_model_query`, this looks for the first
    Bedrock row that matches the query and uses its input/output prices.
    """
    rows = list(rows)
    resolved = []

    for model in frontier_models:
        input_price = model.input_per_1m
        output_price = model.output_per_1m
        note = model.note

        if model.pricing_model_query:
            match = next(
                (row for row in rows if row_matches_query(row, model.pricing_model_query)),
                None,
            )
            if match:
                input_price = match["input_per_1m"]
                output_price = match["output_per_1m"]
            else:
                note = f"{note}; not found in selected-region Bedrock pricing"

        estimated = None
        if input_price is not None and output_price is not None:
            estimated = (input_mtok * input_price) + (output_mtok * output_price)

        resolved.append(
            {
                "provider": model.provider,
                "model": model.model,
                "input_per_1m": input_price,
                "output_per_1m": output_price,
                "estimated_cost": estimated,
                "source": model.source,
                "note": note,
            }
        )

    return resolved


def format_decimal(value: Decimal | None, places: str = "0.000000") -> str:
    """Format a Decimal to fixed places, or `N/A` when missing."""
    if value is None:
        return "N/A"
    return f"{value.quantize(Decimal(places))}"


def cost_multiple(value: Decimal | None, baseline: Decimal | None) -> str:
    """Return `value / baseline` formatted as `Nx`, or `N/A` when undefined."""
    if value is None or baseline is None or baseline == 0:
        return "N/A"
    return f"{(value / baseline).quantize(Decimal('0.1'))}x"


def markdown_escape(value: object) -> str:
    """Escape pipe characters so Markdown tables remain well-formed."""
    return str(value).replace("|", "\\|")


def render_markdown_report(
    rows: list[dict],
    region: str,
    input_mtok: Decimal,
    output_mtok: Decimal,
    thresholds: tuple[tuple[str, Decimal], ...],
    per_tier_limit: int,
    frontier_models: Iterable[FrontierModel] = FRONTIER_MODELS,
    frontier_sources: dict | None = None,
    frontier_last_checked: str = FRONTIER_LAST_CHECKED,
) -> str:
    """Render a Markdown report grouping cheap tiers and benchmarking frontier models."""
    frontier_sources = dict(frontier_sources or FRONTIER_SOURCES)
    grouped = rows_by_tier(rows, thresholds)
    tier_cheapest = {
        tier: tier_rows[0] if tier_rows else None
        for tier, tier_rows in grouped.items()
    }
    frontier_rows = resolve_frontier_models(
        rows,
        input_mtok,
        output_mtok,
        frontier_models,
    )
    unmatched_count = sum(1 for row in rows if not row.get("matched"))

    lines = [
        "# Bedrock Low-Cost Model Benchmark",
        "",
        f"- Region: `{region}`",
        f"- Cost estimate: `{input_mtok}M` input + `{output_mtok}M` output tokens",
        f"- Frontier price baselines last checked: `{frontier_last_checked}`",
        "",
        "## Low-Cost Tiers",
        "",
        "| Tier | Threshold | Models Found | Cheapest Estimate | Cheapest Model |",
        "| --- | ---: | ---: | ---: | --- |",
    ]

    for tier, threshold in thresholds:
        cheapest = tier_cheapest[tier]
        lines.append(
            "| "
            f"{markdown_escape(tier)} | "
            f"<= ${format_decimal(threshold, '0.00')} | "
            f"{len(grouped[tier])} | "
            f"{('$' + format_decimal(cheapest['estimated_cost'])) if cheapest else 'N/A'} | "
            f"{markdown_escape((cheapest.get('model_id') or cheapest['pricing_model']) if cheapest else 'N/A')} |"
        )

    for tier, tier_rows in grouped.items():
        lines.extend(
            [
                "",
                f"## {tier.title()} Models",
                "",
                "| Estimate | Input $/1M | Output $/1M | Provider | Model ID | Pricing model |",
                "| ---: | ---: | ---: | --- | --- | --- |",
            ]
        )
        if not tier_rows:
            lines.append("| N/A | N/A | N/A | N/A | N/A | No models in this tier |")
            continue

        for row in tier_rows[:per_tier_limit]:
            lines.append(
                "| "
                f"${format_decimal(row['estimated_cost'])} | "
                f"${format_decimal(row['input_per_1m'])} | "
                f"${format_decimal(row['output_per_1m'])} | "
                f"{markdown_escape(row['provider'] or 'Unmatched')} | "
                f"{markdown_escape(row['model_id'] or '')} | "
                f"{markdown_escape(row['pricing_model'])} |"
            )

    tier_headers = [tier for tier, _ in thresholds]
    lines.extend(
        [
            "",
            "## Frontier Benchmark",
            "",
            "| Provider | Model | Input $/1M | Output $/1M | Estimate | "
            + " | ".join(f"vs {tier}" for tier in tier_headers)
            + " | Note |",
            "| --- | --- | ---: | ---: | ---: | "
            + " | ".join("---:" for _ in tier_headers)
            + " | --- |",
        ]
    )

    for row in frontier_rows:
        tier_multiples = [
            cost_multiple(
                row["estimated_cost"],
                tier_cheapest[tier]["estimated_cost"] if tier_cheapest[tier] else None,
            )
            for tier in tier_headers
        ]
        lines.append(
            "| "
            f"{markdown_escape(row['provider'])} | "
            f"{markdown_escape(row['model'])} | "
            f"{('$' + format_decimal(row['input_per_1m'])) if row['input_per_1m'] is not None else 'N/A'} | "
            f"{('$' + format_decimal(row['output_per_1m'])) if row['output_per_1m'] is not None else 'N/A'} | "
            f"{('$' + format_decimal(row['estimated_cost'])) if row['estimated_cost'] is not None else 'N/A'} | "
            + " | ".join(tier_multiples)
            + f" | {markdown_escape(row['note'])} |"
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            f"- `{unmatched_count}` Bedrock pricing rows did not match an active model catalog entry; they are retained because pricing can appear before catalog matching is exact.",
            "- Anthropic, OpenAI, and Google frontier prices are static reference data in this script and should be refreshed when provider pricing pages change.",
            "- Meta benchmark prices are resolved from the selected region's Bedrock pricing catalog because Meta open-weight models do not have one canonical direct hosted API price.",
            "- Sources:",
        ]
    )

    for name, url in frontier_sources.items():
        lines.append(f"  - {name}: {url}")

    return "\n".join(lines)


def load_rows(region: str, input_mtok: Decimal, output_mtok: Decimal) -> list[dict]:
    """Fetch catalog + pricing and return enriched rows with blended estimates."""
    catalog = get_on_demand_text_models(region)
    prices = get_bedrock_token_prices(region)
    rows = build_rows(catalog, prices, input_mtok, output_mtok)
    LOG.info(
        "Built %d pricing rows (catalog entries=%d, pricing keys=%d)",
        len(rows),
        len(catalog),
        len(prices),
    )
    if not rows:
        LOG.warning(
            "No blended pricing rows were produced; verify region supports Bedrock "
            "and pricing returned input+output pairs."
        )
    return rows


def make_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for this script."""
    parser = argparse.ArgumentParser(
        description=(
            "Explore Bedrock on-demand text token pricing for a region and "
            "estimate blended request cost from an input/output token mix."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("cheap", "report"),
        default="cheap",
        help="Output mode: compact table (cheap) or Markdown report (report).",
    )
    parser.add_argument(
        "--region",
        default="us-east-1",
        help="Bedrock region code to query for pricing and model availability.",
    )
    parser.add_argument(
        "--input-mtok",
        type=decimal_arg,
        default=Decimal("1.0"),
        help="Estimated input tokens in millions used for blended cost.",
    )
    parser.add_argument(
        "--output-mtok",
        type=decimal_arg,
        default=Decimal("0.2"),
        help="Estimated output tokens in millions used for blended cost.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Maximum number of rows to print in cheap mode.",
    )
    parser.add_argument(
        "--provider",
        help="Filter to a provider substring (e.g. Amazon, Anthropic, Mistral).",
    )
    parser.add_argument(
        "--model-query",
        help="Search across pricing model strings, catalog names, IDs, and providers.",
    )
    parser.add_argument(
        "--max-input-price",
        type=decimal_arg,
        help="Filter out rows whose input token price exceeds this $/1M value.",
    )
    parser.add_argument(
        "--max-output-price",
        type=decimal_arg,
        help="Filter out rows whose output token price exceeds this $/1M value.",
    )
    parser.add_argument(
        "--max-estimated-cost",
        type=decimal_arg,
        help="Filter out rows whose blended estimate exceeds this value.",
    )
    parser.add_argument(
        "--min-estimated-cost",
        type=decimal_arg,
        help="Filter out rows whose blended estimate is below this value.",
    )
    parser.add_argument(
        "--include-unmatched",
        action="store_true",
        default=True,
        help="Keep pricing rows that do not match an active Bedrock catalog entry.",
    )
    parser.add_argument(
        "--matched-only",
        action="store_false",
        dest="include_unmatched",
        help="Only show rows that match an active Bedrock catalog entry.",
    )
    parser.add_argument(
        "--sort",
        choices=("estimated", "input", "output", "provider"),
        default="estimated",
        help="Sort key for cheap mode output.",
    )
    parser.add_argument(
        "--tier-thresholds",
        type=parse_tier_thresholds,
        default=DEFAULT_TIER_THRESHOLDS,
        help="Comma-separated name=value cost bands, e.g. ultra-low=0.05,low=0.15.",
    )
    parser.add_argument(
        "--per-tier-limit",
        type=int,
        default=10,
        help="Maximum models listed per tier in report mode.",
    )
    parser.add_argument(
        "--frontier-config",
        help="YAML file that overrides the built-in frontier model benchmark list.",
    )
    parser.add_argument(
        "--write-default-frontier-config",
        nargs="?",
        const=str(DEFAULT_FRONTIER_CONFIG_PATH),
        metavar="PATH",
        help=(
            "Create a YAML frontier config populated from the built-in defaults. "
            f"Defaults to {DEFAULT_FRONTIER_CONFIG_PATH} when PATH is omitted."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the destination for --write-default-frontier-config.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="count",
        default=0,
        help="Increase log verbosity (-v for INFO, -vv for DEBUG). Default is WARNING.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=None,
        help="Set Python log level explicitly (overrides -v).",
    )
    return parser


def _run_cli(args: argparse.Namespace) -> None:
    """Execute CLI logic after arguments are parsed (raises `ModelPricingUserError`)."""
    if args.write_default_frontier_config:
        write_default_frontier_config(
            args.write_default_frontier_config,
            force=args.force,
        )
        return

    rows = load_rows(args.region, args.input_mtok, args.output_mtok)
    rows = filter_rows(
        rows,
        provider=args.provider,
        model_query=args.model_query,
        max_input_price=args.max_input_price,
        max_output_price=args.max_output_price,
        max_estimated_cost=args.max_estimated_cost,
        min_estimated_cost=args.min_estimated_cost,
        include_unmatched=args.include_unmatched,
    )
    rows = sort_rows(rows, args.sort)

    if args.mode == "report":
        frontier_models, frontier_sources, frontier_last_checked = load_frontier_config(
            args.frontier_config
        )
        print(
            render_markdown_report(
                rows,
                region=args.region,
                input_mtok=args.input_mtok,
                output_mtok=args.output_mtok,
                thresholds=args.tier_thresholds,
                per_tier_limit=args.per_tier_limit,
                frontier_models=frontier_models,
                frontier_sources=frontier_sources,
                frontier_last_checked=frontier_last_checked,
            )
        )
        return

    print(
        render_cheap_table(
            rows,
            region=args.region,
            input_mtok=args.input_mtok,
            output_mtok=args.output_mtok,
            limit=args.limit,
        )
    )


def main() -> None:
    """CLI entrypoint."""
    parser = make_parser()
    args = parser.parse_args()
    configure_logging(args.verbose, args.log_level)

    try:
        _run_cli(args)
    except ModelPricingUserError as exc:
        print(f"Error: {exc.message}", file=sys.stderr)
        if exc.hint:
            print(f"What you can try: {exc.hint}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nStopped by user.", file=sys.stderr)
        sys.exit(130)
    except BrokenPipeError:
        LOG.debug("Output pipe closed")
        sys.exit(0)
    except Exception as exc:
        LOG.exception("Unexpected error: %s", exc)
        print(
            "Error: Something unexpected went wrong while fetching or formatting pricing.",
            file=sys.stderr,
        )
        print(
            "What you can try: Run with `-vv` for debug logs, verify AWS credentials "
            "and `--region`, then retry. If it persists, report the traceback.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
