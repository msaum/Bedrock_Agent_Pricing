## Model pricing + low-cost benchmark for Bedrock

`model_pricing.py` pulls **Amazon Bedrock on-demand TEXT model pricing** for a
target region, estimates blended request cost from an input/output token mix,
and can emit either:

- a compact terminal table to find **cheap testing models**, or
- a Markdown report that buckets models into tiers and compares them against a
  configurable set of **frontier model** baselines.

This tool is intentionally lightweight and only depends on `boto3` and `PyYAML`.

### Prerequisites

- **Python**: 3.10+
- **AWS credentials**: any standard AWS auth method `boto3` supports
  (env vars, `~/.aws/credentials`, SSO, IAM role, etc.)
- **AWS permissions** (minimum):
  - `bedrock:ListFoundationModels`
  - `pricing:GetProducts`

If you use a locked-down policy, note that the script calls:
- Bedrock in the target region you pass via `--region`
- AWS Pricing API via `us-east-1` (AWS constraint), filtered by `regionCode=<your region>`

### Install + run with `uv`

This folder is a small standalone Python project (it includes `pyproject.toml`).

Install `uv` (recommended):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then run the script without manually managing a venv:

```bash
cd model_pricing
uv run python -m model_pricing --region us-east-1 --input-mtok 1 --output-mtok 0.2
```

Useful `uv` workflows:

```bash
# Create a local virtualenv in .venv (optional)
cd model_pricing
uv venv

# Install dependencies into that venv
uv pip install -r requirements.txt

# Run using the venv interpreter explicitly (equivalent to uv run)
.venv/bin/python -m model_pricing --region us-east-1
```

### Install without `uv` (pip)

```bash
cd model_pricing
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m model_pricing --region us-east-1
```

### Logging and error messages

By default the tool only logs warnings and errors to stderr. For progress and AWS
debug detail:

```bash
cd model_pricing
uv run python -m model_pricing -v --region us-east-1
uv run python -m model_pricing -vv --region us-east-1
uv run python -m model_pricing --log-level DEBUG --region us-east-1
```

Expected failures (missing credentials, denied IAM, bad YAML, missing files)
print a short plain-English **Error:** line and a **What you can try:** hint.
Unexpected failures log a full traceback at ERROR when using `-vv`.

### Mode: cheap (default)

Find low-cost models for testing/benchmarking quickly.

```bash
cd model_pricing
uv run python -m model_pricing \
  --region us-east-1 \
  --input-mtok 1 \
  --output-mtok 0.2
```

The default output is a compact table sorted by estimated cost:

```text
Region: us-east-1 | Cost estimate: 1M input + 0.2M output tokens

     Est $    Input $/1M    Output $/1M  Provider        Model ID                                       Pricing model
------------------------------------------------------------------------------------------------------------------------
  0.024000      0.020000       0.020000                                                                 Voxtral Mini 1.0
  0.028000      0.000000       0.140000  Amazon          amazon.nova-micro-v1:0                         Nova Micro
  0.048000      0.000000       0.240000  Amazon          amazon.nova-lite-v1:0                          Nova Lite
```

Useful filters:

```bash
# Show only Amazon models.
uv run python -m model_pricing --provider Amazon

# Search model IDs, catalog names, providers, and pricing-model names.
uv run python -m model_pricing --model-query nova

# Cap the blended estimate and sort by output-token price.
uv run python -m model_pricing \
  --max-estimated-cost 0.15 \
  --sort output

# Only show rows that match an active Bedrock catalog model.
uv run python -m model_pricing --matched-only
```

Supported search options:

- `--provider`
- `--model-query`
- `--max-input-price`
- `--max-output-price`
- `--max-estimated-cost`
- `--min-estimated-cost`
- `--include-unmatched`
- `--matched-only`
- `--sort estimated|input|output|provider`
- `--limit`

Unmatched pricing rows are retained by default to preserve visibility into AWS
pricing entries that do not currently match a Bedrock catalog entry exactly.
Use `--matched-only` when you only want active catalog matches.

### Mode: report

Report mode emits Markdown that groups low-cost Bedrock models into cost tiers
and compares those tiers against current frontier-model price baselines from
Anthropic, Google, OpenAI, and Meta.

```bash
uv run python -m model_pricing \
  --mode report \
  --region us-east-1 \
  --input-mtok 1 \
  --output-mtok 0.2
```

To save the report:

```bash
uv run python -m model_pricing --mode report > model-cost-report.md
```

Default low-cost tiers are based on the same blended estimate used by cheap
search:

| Tier | Blended cost threshold |
| --- | ---: |
| `ultra-low` | `<= $0.05` |
| `low` | `<= $0.15` |
| `budget` | `<= $0.50` |
| `value` | `<= $1.00` |

Override the bands when a different workload profile needs different cutoffs:

```bash
uv run python -m model_pricing \
  --mode report \
  --tier-thresholds ultra-low=0.03,low=0.10,budget=0.35,value=0.75
```

The Anthropic, OpenAI, and Google frontier benchmark prices default to the
hardcoded reference data in `model_pricing.py`, with source URLs and a
`last_checked` date. Meta benchmark prices are resolved from the selected
region's Bedrock pricing catalog because Meta open-weight models do not have one
canonical direct hosted API price.

### Frontier model config (optional)

The report can read frontier benchmark models from YAML while keeping the
hardcoded list as the fallback default.

Create a config file from the built-in defaults:

```bash
uv run python -m model_pricing --write-default-frontier-config
```

Overwrite an existing generated config:

```bash
uv run python -m model_pricing \
  --write-default-frontier-config \
  --force
```

Use the external config in report mode:

```bash
uv run python -m model_pricing \
  --mode report \
  --frontier-config model_pricing/frontier_models.yaml
```

The YAML schema is intentionally small:

```yaml
schema_version: 1
last_checked: "2026-05-06"
sources:
  Anthropic: https://platform.claude.com/docs/en/about-claude/pricing
models:
  - provider: Anthropic
    model: Claude Sonnet 4.6
    input_per_1m: "3"
    output_per_1m: "15"
    source: Anthropic
    note: ""
  - provider: Meta
    model: Llama 4 Scout 17B Instruct
    input_per_1m: null
    output_per_1m: null
    source: Meta
    pricing_model_query: Llama 4 Scout
    note: resolved from the Bedrock pricing catalog for the selected region
```

Use quoted strings for decimal prices to avoid YAML float formatting surprises.
For provider-hosted models without one canonical direct API price, set
`input_per_1m` and `output_per_1m` to `null` and provide a
`pricing_model_query` that can be resolved from the Bedrock pricing catalog.

### Practical shortlist

For cheap generalized agent test runs, start with the report mode and compare
the cheapest tier models against the frontier benchmark. In practice, these
families are usually worth testing first when they are available in the target
region:

| Candidate | Why it belongs on the test list |
| --- | --- |
| **Amazon Nova Micro / Nova Lite** | Strong defaults for validating orchestration, tools, prompts, and error handling at very low blended cost. |
| **NVIDIA Nemotron Nano / Super** | Low Bedrock token rates in US regions, useful as a second provider family when availability and behavior fit. |
| **Ministral 3B / 8B / 14B** | Very low cost, but benchmark behavior carefully before using as a frontier drop-in. |
| **Gemma / Qwen / gpt-oss budget models** | Often competitive for cheap testing, especially when the workflow needs a non-Amazon provider. |
| **Kimi / Mistral Large / Claude Haiku-class models** | Higher cost, but useful when the cheapest tier fails behaviorally and the report shows the cost increase is acceptable. |

### Troubleshooting

- **AccessDenied for Bedrock**: ensure the identity has `bedrock:ListFoundationModels`
  and that Bedrock is enabled in the target region.
- **AccessDenied for Pricing**: ensure the identity has `pricing:GetProducts`.
- **Empty results**: the script filters to ACTIVE, on-demand, TEXT models. Some
  regions have limited availability.
- **Unexpected “unmatched” rows**: pricing sometimes appears before catalog
  naming aligns. Use `--matched-only` if you only want catalog matches.
