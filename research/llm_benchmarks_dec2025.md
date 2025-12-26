# LLM Benchmarks - December 2025

Source: llm-stats.com (Updated Dec 25, 2025)

## Top Models Ranked by Performance

| Rank | Model | Provider | Code Arena | Chat Arena | GPQA | SWE-Bench | Context | Input $/M | Output $/M |
|------|-------|----------|------------|------------|------|-----------|---------|-----------|------------|
| 1 | Gemini 3 Pro | Google | 1,219 | 1,194 | 91.9% | 76.2% | 1.0M | $2.00 | $12.00 |
| 2 | Claude Opus 4.5 | Anthropic | 1,100 | 1,330 | 87.0% | 80.9% | 200K | $5.00 | $25.00 |
| 3 | GPT-5.2 | OpenAI | 997 | 1,087 | 92.4% | 80.0% | 400K | $1.75 | $14.00 |
| 4 | Gemini 3 Flash | Google | 924 | 396 | 90.4% | 78.0% | 1.0M | $0.50 | $3.00 |
| 5 | GLM-4.7 | Zhipu AI | 907 | — | 85.7% | 73.8% | 205K | $0.60 | $2.20 |
| 6 | MiniMax M2.1 | MiniMax | 631 | -796 | 81.0% | 67.0% | 1.0M | $0.30 | $1.20 |
| 7 | GLM-4.6 | Zhipu AI | 604 | 934 | 81.0% | 68.0% | 131K | $0.55 | $2.19 |
| 8 | MiMo-V2-Flash | Xiaomi | 554 | 1,229 | 83.7% | 73.4% | 256K | $0.10 | $0.30 |
| 9 | Gemini 2.5 Pro | Google | 499 | 184 | 83.0% | 63.2% | 1.0M | $1.25 | $10.00 |
| 10 | GLM-4.5 | Zhipu AI | 389 | 1,369 | 79.1% | 64.2% | 131K | $0.40 | $1.60 |
| 11 | Claude Opus 4 | Anthropic | 288 | -948 | 79.6% | 72.5% | 200K | $15.00 | $75.00 |
| 12 | DeepSeek-V3.2-Speciale | DeepSeek | 270 | 1,148 | — | 73.1% | 131K | $0.28 | $0.42 |
| 13 | Claude Opus 4.1 | Anthropic | 226 | -368 | 80.9% | 74.5% | 200K | $15.00 | $75.00 |
| 14 | GPT-4.1 | OpenAI | 219 | 404 | 66.3% | 54.6% | 1.0M | $2.00 | $8.00 |
| 15 | Claude Sonnet 4.5 | Anthropic | 198 | 715 | 83.4% | — | 200K | $3.00 | $15.00 |
| 16 | GPT-4.1 mini | OpenAI | 108 | 442 | 65.0% | 23.6% | 1.0M | $0.40 | $1.60 |
| 17 | Claude Sonnet 4 | Anthropic | 95 | -314 | 75.4% | 72.7% | 200K | $3.00 | $15.00 |

## Key Observations

### Top Performers by Category:
- **Overall Best**: Gemini 3 Pro (highest Code Arena score, excellent across all metrics)
- **Best Chat**: Claude Opus 4.5 (1,330 Chat Arena score)
- **Best GPQA (Reasoning)**: GPT-5.2 (92.4%)
- **Best SWE-Bench (Coding)**: Claude Opus 4.5 (80.9%)
- **Best Value**: MiMo-V2-Flash or DeepSeek-V3.2-Speciale (very low cost, good performance)

### Latest Releases (December 2025):
- MiniMax M2.1 - Dec 23
- GLM-4.7 - Dec 22
- Gemini 3 Flash - Dec 17
- MiMo-V2-Flash - Dec 16
- GPT-5.2 - Dec 11

## Recommendation for Signal Engine

For the Stratos Signal Engine AI Filtering Layer, the best options are:
1. **GPT-5.2** - Best reasoning (GPQA 92.4%), excellent coding, good balance
2. **Gemini 3 Pro** - Top overall performer, 1M context window
3. **Claude Opus 4.5** - Best chat and coding benchmarks

## GPT-5.2 API Details (from OpenAI Platform)

**Model ID:** `gpt-5.2-2025-12-11` (alias: `gpt-5.2`)

**Specifications:**
- Context Window: 400,000 tokens
- Max Output Tokens: 128,000
- Knowledge Cutoff: Aug 31, 2025
- Reasoning: Highest level
- Speed: Medium

**Pricing (per 1M tokens):**
- Input: $1.75
- Cached Input: $0.175
- Output: $14.00

**Features:**
- Streaming: Supported
- Function Calling: Supported
- Structured Outputs: Supported
- MCP: Supported

**Endpoints:**
- Chat Completions: v1/chat/completions
- Responses: v1/responses
- Batch: v1/batch

## Final Recommendation

For the Stratos Signal Engine, we should use **GPT-5.2** (`gpt-5.2`) as it:
1. Has the highest reasoning capability (92.4% GPQA)
2. Excellent for coding and agentic tasks
3. 400K context window - perfect for batch processing 100-500 assets
4. Supports structured outputs for consistent signal formatting
5. Function calling support for potential tool integration
