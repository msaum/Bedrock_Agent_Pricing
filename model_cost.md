# Bedrock Low-Cost Model Benchmark

- Region: `us-east-1`
- Cost estimate: `1.0M` input + `0.2M` output tokens
- Frontier price baselines last checked: `2026-05-06`

## Low-Cost Tiers

| Tier | Threshold | Models Found | Cheapest Estimate | Cheapest Model |
| --- | ---: | ---: | ---: | --- |
| ultra-low | <= $0.05 | 5 | $0.024000 | Voxtral Mini 1.0 |
| low | <= $0.15 | 17 | $0.054000 | NVIDIA Nemotron Nano 2 |
| budget | <= $0.50 | 23 | $0.158000 | google.gemma-3-27b-it |
| value | <= $1.00 | 11 | $0.520000 | zai.glm-4.7-flash |

## Ultra-Low Models

| Estimate | Input $/1M | Output $/1M | Provider | Model ID | Pricing model |
| ---: | ---: | ---: | --- | --- | --- |
| $0.024000 | $0.020000 | $0.020000 | Unmatched |  | Voxtral Mini 1.0 |
| $0.028000 | $0.000000 | $0.140000 | Amazon | amazon.nova-micro-v1:0 | Nova Micro |
| $0.028000 | $0.020000 | $0.040000 | Google | google.gemma-3-4b-it | Gemma 3 4B |
| $0.048000 | $0.000000 | $0.240000 | Amazon | amazon.nova-lite-v1:0 | Nova Lite |
| $0.050000 | $0.030000 | $0.100000 | OpenAI | openai.gpt-oss-safeguard-20b | GPT OSS Safeguard 20B |

## Low Models

| Estimate | Input $/1M | Output $/1M | Provider | Model ID | Pricing model |
| ---: | ---: | ---: | --- | --- | --- |
| $0.054000 | $0.030000 | $0.120000 | Unmatched |  | NVIDIA Nemotron Nano 2 |
| $0.054000 | $0.030000 | $0.120000 | NVIDIA | nvidia.nemotron-nano-3-30b | Nemotron Nano 3 30B |
| $0.060000 | $0.050000 | $0.050000 | Mistral AI | mistral.ministral-3-3b-instruct | Ministral 3B 3.0 |
| $0.065000 | $0.035000 | $0.150000 | OpenAI | openai.gpt-oss-20b-1:0 | gpt-oss-20b |
| $0.075000 | $0.035000 | $0.200000 | Z.AI | zai.glm-4.7-flash | GLM 4.7 Flash |
| $0.080000 | $0.050000 | $0.150000 | Unmatched |  | Voxtral Small 1.0 |
| $0.080000 | $0.050000 | $0.150000 | Google | google.gemma-3-12b-it | Gemma 3 12B |
| $0.084000 | $0.070000 | $0.070000 | Unmatched |  | Ministral 8B 3.0 |
| $0.108000 | $0.060000 | $0.240000 | Unmatched |  | Nova Sonic |
| $0.120000 | $0.100000 | $0.100000 | Unmatched |  | Llama 3.2 1B |

## Budget Models

| Estimate | Input $/1M | Output $/1M | Provider | Model ID | Pricing model |
| ---: | ---: | ---: | --- | --- | --- |
| $0.158000 | $0.120000 | $0.190000 | Google | google.gemma-3-27b-it | Gemma 3 27B |
| $0.160000 | $0.100000 | $0.300000 | Unmatched |  | NVIDIA Nemotron Nano 2 VL |
| $0.180000 | $0.150000 | $0.150000 | Unmatched |  | Llama 3.2 3B |
| $0.190000 | $0.150000 | $0.200000 | Unmatched |  | Titan Text G1 Lite |
| $0.190000 | $0.150000 | $0.200000 | Mistral AI | mistral.mistral-7b-instruct-v0:2 | Mistral 7B |
| $0.190000 | $0.070000 | $0.600000 | Qwen | qwen.qwen3-next-80b-a3b | Qwen3 Next 80B A3B |
| $0.192000 | $0.160000 | $0.160000 | Unmatched |  | Llama 3.2 11B |
| $0.264000 | $0.220000 | $0.220000 | Unmatched |  | Llama 3.1 8B |
| $0.270000 | $0.150000 | $0.600000 | MiniMax | minimax.minimax-m2 | MiniMax M2.5 |
| $0.270000 | $0.150000 | $0.600000 | MiniMax | minimax.minimax-m2 | Minimax M2 |

## Value Models

| Estimate | Input $/1M | Output $/1M | Provider | Model ID | Pricing model |
| ---: | ---: | ---: | --- | --- | --- |
| $0.520000 | $0.300000 | $1.100000 | Z.AI | zai.glm-4.7-flash | GLM 4.7 |
| $0.526000 | $0.260000 | $1.330000 | Qwen | qwen.qwen3-vl-235b-a22b | Qwen3 VL 235B A22B |
| $0.550000 | $0.300000 | $1.250000 | Moonshot AI | moonshot.kimi-k2-thinking | Kimi K2 Thinking |
| $0.590000 | $0.450000 | $0.700000 | Mistral AI | mistral.mixtral-8x7b-instruct-v0:1 | Mixtral 8x7B |
| $0.600000 | $0.300000 | $1.500000 | Moonshot AI | moonshotai.kimi-k2.5 | Kimi K2.5 |
| $0.800000 | $0.500000 | $1.500000 | Unmatched |  | Titan Text G1 Premier |
| $0.820000 | $0.500000 | $1.600000 | Z.AI | zai.glm-5 | GLM 5 |
| $0.864000 | $0.720000 | $0.720000 | Unmatched |  | Llama 3.1 70B |
| $0.864000 | $0.720000 | $0.720000 | Unmatched |  | Llama 3.2 90B |
| $0.864000 | $0.720000 | $0.720000 | Unmatched |  | Llama 3.3 70B |

## Frontier Benchmark

| Provider | Model | Input $/1M | Output $/1M | Estimate | vs ultra-low | vs low | vs budget | vs value | Note |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Anthropic | Claude Opus 4.7 | $5.000000 | $25.000000 | $10.000000 | 416.7x | 185.2x | 63.3x | 19.2x |  |
| Anthropic | Claude Sonnet 4.6 | $3.000000 | $15.000000 | $6.000000 | 250.0x | 111.1x | 38.0x | 11.5x |  |
| Anthropic | Claude Haiku 4.5 | $1.000000 | $5.000000 | $2.000000 | 83.3x | 37.0x | 12.7x | 3.8x |  |
| OpenAI | gpt-5.5 | $5.000000 | $30.000000 | $11.000000 | 458.3x | 203.7x | 69.6x | 21.2x | short-context standard pricing |
| OpenAI | gpt-5.5-pro | $30.000000 | $180.000000 | $66.000000 | 2750.0x | 1222.2x | 417.7x | 126.9x | short-context standard pricing |
| OpenAI | gpt-5.4 | $2.500000 | $15.000000 | $5.500000 | 229.2x | 101.9x | 34.8x | 10.6x | short-context standard pricing |
| OpenAI | gpt-5.4-mini | $0.750000 | $4.500000 | $1.650000 | 68.8x | 30.6x | 10.4x | 3.2x | short-context standard pricing |
| Google | gemini-3.1-pro-preview | $2.000000 | $12.000000 | $4.400000 | 183.3x | 81.5x | 27.8x | 8.5x | standard pricing, prompts <= 200k tokens |
| Google | gemini-3-flash-preview | $0.500000 | $3.000000 | $1.100000 | 45.8x | 20.4x | 7.0x | 2.1x | standard text pricing |
| Google | gemini-3.1-flash-lite-preview | $0.250000 | $1.500000 | $0.550000 | 22.9x | 10.2x | 3.5x | 1.1x | standard text pricing |
| Meta | Llama 4 Maverick 17B Instruct | $0.240000 | $0.970000 | $0.434000 | 18.1x | 8.0x | 2.7x | 0.8x | resolved from the Bedrock pricing catalog for the selected region |
| Meta | Llama 4 Scout 17B Instruct | $0.170000 | $0.660000 | $0.302000 | 12.6x | 5.6x | 1.9x | 0.6x | resolved from the Bedrock pricing catalog for the selected region |
| Meta | Llama 3.3 70B Instruct | $0.720000 | $0.720000 | $0.864000 | 36.0x | 16.0x | 5.5x | 1.7x | resolved from the Bedrock pricing catalog for the selected region |

## Notes

- `26` Bedrock pricing rows did not match an active model catalog entry; they are retained because pricing can appear before catalog matching is exact.
- Anthropic, OpenAI, and Google frontier prices are static reference data in this script and should be refreshed when provider pricing pages change.
- Meta benchmark prices are resolved from the selected region's Bedrock pricing catalog because Meta open-weight models do not have one canonical direct hosted API price.
- Sources:
  - Anthropic: https://platform.claude.com/docs/en/about-claude/pricing
  - Anthropic models: https://platform.claude.com/docs/en/about-claude/models/overview
  - OpenAI: https://developers.openai.com/api/docs/pricing
  - Google: https://ai.google.dev/gemini-api/docs/pricing
  - Meta: https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards-meta.html
