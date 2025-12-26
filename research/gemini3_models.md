# Gemini 3 Model IDs (December 2025)

From official Google documentation:

| Model | Model ID | Context Window | Pricing |
|-------|----------|----------------|---------|
| Gemini 3 Pro | `gemini-3-pro-preview` | 1M / 64k | $2 / $12 |
| **Gemini 3 Flash** | `gemini-3-flash-preview` | 1M / 64k | $0.50 / $3 |
| Gemini 3 Pro Image | `gemini-3-pro-image-preview` | 65k / 32k | $2 / $0.134 |

## Usage with OpenAI-compatible API

Base URL: `https://generativelanguage.googleapis.com/v1beta/openai/`

```python
from openai import OpenAI

client = OpenAI(
    api_key="YOUR_GEMINI_API_KEY",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

response = client.chat.completions.create(
    model="gemini-3-flash-preview",  # or gemini-3-pro-preview
    messages=[{"role": "user", "content": "Hello!"}]
)
```
