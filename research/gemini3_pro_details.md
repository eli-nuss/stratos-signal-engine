# Gemini 3 Pro - Model Details

Source: Google AI for Developers (ai.google.dev)

## Model Information

**Model Code:** `gemini-3-pro-preview`

**Description:** The best model in the world for multimodal understanding, and our most powerful agentic and vibe-coding model yet, delivering richer visuals and deeper interactivity, all built on a foundation of state-of-the-art reasoning.

## Supported Data Types

**Inputs:** Text, Image, Video, Audio, and PDF
**Output:** Text

## Capabilities (from screenshot)

- **Batch API:** Supported
- **Caching:** Supported
- **Code execution:** Supported
- **File search:** Supported
- **Function calling:** Supported
- **Grounding with Google Maps:** Not supported
- **Image generation:** Not supported
- **Live API:** Not supported
- **Search grounding:** Supported
- **Structured outputs:** Supported
- **Thinking:** Supported
- **URL context:** Supported

## Context Window

- **Max output tokens:** 65,536

## Key Advantages for Signal Engine

1. **1M context window** - Can process significantly more assets per batch
2. **Structured outputs** - Perfect for consistent signal formatting
3. **Function calling** - Enables tool integration
4. **Thinking capability** - Better reasoning for complex analysis
5. **Multimodal** - Can analyze charts if needed in future

## API Access

Available via Google AI API with model code: `gemini-3-pro-preview`

## OpenAI Compatibility

Gemini models can be accessed using the OpenAI Python library with just 3 line changes:

```python
from openai import OpenAI

client = OpenAI(
    api_key="GEMINI_API_KEY",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

response = client.chat.completions.create(
    model="gemini-3-pro-preview",  # or gemini-2.5-flash
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain to me how AI works"}
    ]
)
```

**Key Points:**
- Use `base_url="https://generativelanguage.googleapis.com/v1beta/openai/"`
- Use Gemini API key (get from Google AI Studio)
- Supports: streaming, function calling, structured outputs, thinking
- Thinking levels for Gemini 3: `low`, `high` (via `reasoning_effort` parameter)
