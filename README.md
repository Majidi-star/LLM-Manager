# 🧠 LLM Core


<div align="center">

[![Official Portfolio & Projects](https://img.shields.io/badge/%F0%9F%8C%90_Portfolio-binakod.ir-6366f1?style=for-the-badge&logo=google-chrome&logoColor=white)](https://binakod.ir/r/llm-manager)

**[🇬🇧 English Portfolio](https://binakod.ir/en/)** &nbsp;•&nbsp; **[🇮🇷 نمونه‌کارها (فارسی)](https://binakod.ir/)**

<sub>*(Automatic language redirection based on visitor preference / هدایت خودکار بر اساس زبان مرورگر)*</sub>

</div>

---

A reusable, async-first Python framework for managing multiple LLM providers with built-in **rate limiting**, **context window management**, **retry logic**, and **full request logging**.

Built to be imported and used across multiple agents — write once, use everywhere.

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Multi-Provider** | NVIDIA AI Endpoints + Google AI Studio (Gemini) |
| **Rate Limiting** | Rolling window (per-second, per-minute, per-day) with SQLite persistence |
| **Context Trimming** | Automatic message trimming via tiktoken with 10% safety buffer |
| **Retry Logic** | Exponential backoff (configurable attempts, e.g. 1s → 2s → 4s) |
| **Request Logging** | Full input/output/thinking/error history in SQLite |
| **Structured Output** | Native Pydantic schema support via `.with_structured_output()` |
| **Tool Calling** | Bind tools to any model via `.bind_tools()` |
| **Thinking Support** | Extracts reasoning content (e.g. DeepSeek thinking) into separate DB column |
| **Chat History** | Optional multi-turn conversation tracking with automatic trimming |
| **Multi-Process Safe** | SQLite WAL mode + retry-on-lock for concurrent agent access |
| **Async First** | All operations are async (`ainvoke`, `aiosqlite`) — never blocks your agent |

## 📁 Project Structure

```
├── llm_core/
│   ├── __init__.py          # Public API exports
│   ├── config.py            # Pydantic configuration models
│   ├── db.py                # Async SQLite (rate limiting + logging)
│   ├── rate_limiter.py      # Rolling window rate limiter
│   ├── context_manager.py   # Token counting & message trimming
│   ├── providers.py         # NVIDIA & Google provider wrappers
│   └── llm_service.py       # Main unified API (the entry point)
├── examples/
│   └── basic_usage.py       # Usage examples for all features
├── tests/
│   └── test_llm_core.py     # 43 unit tests
├── data/                    # SQLite DB files (auto-created)
├── .env.example             # API key template
├── .gitignore
└── requirements.txt
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up API Keys

```bash
cp .env.example .env
```

Edit `.env` with your actual keys:

```env
NVIDIA_API_KEY=nvapi-xxxxxxxxxxxx
GOOGLE_API_KEY=AIzaxxxxxxxxxxxxxxx
```

### 3. Use It

```python
import asyncio
from langchain_core.messages import HumanMessage
from llm_core import LLMConfig, ModelConfig, RateLimitConfig, LLMService

async def main():
    service = LLMService(
        config=LLMConfig(),  # Reads API keys from .env automatically
        model_config=ModelConfig(
            provider="nvidia",
            model_name="deepseek-ai/deepseek-v3.2",
            temperature=0.7,
            max_tokens=4096,
        ),
        agent_name="my_agent",
        node_name="main",
    )
    await service.initialize()

    response = await service.ainvoke([
        HumanMessage(content="Explain quantum computing in 2 sentences.")
    ])
    print(response.content)

    await service.close()

asyncio.run(main())
```

> **Note:** If running from outside the project root, set `PYTHONPATH`:
> ```bash
> export PYTHONPATH="/path/to/Researcher Agent"  # Linux/Mac
> $env:PYTHONPATH = "c:\Projects\Researcher Agent"  # PowerShell
> ```

## 📖 Usage Guide

### Basic Invocation

```python
response = await service.ainvoke([
    HumanMessage(content="What is machine learning?")
])
print(response.content)
```

### Chat with History

```python
from langchain_core.messages import SystemMessage

service.enable_chat_history(
    system_message=SystemMessage(content="You are a research assistant.")
)

reply1 = await service.chat("What is deep learning?")
reply2 = await service.chat("How does it differ from ML?")  # Remembers context!

# Clear or disable when done
service.clear_chat_history()
service.disable_chat_history()
```

### Structured Output (Pydantic)

```python
from pydantic import BaseModel, Field

class Summary(BaseModel):
    title: str = Field(description="Topic title")
    key_points: list[str] = Field(description="Key points")
    confidence: float = Field(ge=0, le=1)

result = await service.ainvoke_structured(
    messages=[HumanMessage(content="Summarize transformer architecture")],
    schema=Summary,
)
print(result.title)        # "Transformer Architecture"
print(result.key_points)   # ["Self-attention...", "Encoder-decoder..."]
print(result.confidence)   # 0.95
```

### Tool Calling

```python
from langchain_core.tools import tool

@tool
def search_papers(query: str) -> str:
    """Search for research papers."""
    return f"Found 3 papers about: {query}"

response = await service.ainvoke_with_tools(
    messages=[HumanMessage(content="Find papers about attention mechanisms")],
    tools=[search_papers],
)
print(response.tool_calls)  # [{'name': 'search_papers', 'args': {...}}]
```

### Using with LangGraph

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Annotated
from langchain_core.messages import BaseMessage
import operator

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]

# Create service (one per agent, reuse across nodes)
service = LLMService(
    config=LLMConfig(),
    model_config=ModelConfig(provider="google", model_name="gemini-2.5-pro"),
    agent_name="researcher",
    node_name="think",
)

async def think_node(state: AgentState):
    service.update_node_name("think")  # Updates logging context
    response = await service.ainvoke(state["messages"])
    return {"messages": [response]}

async def analyze_node(state: AgentState):
    service.update_node_name("analyze")
    response = await service.ainvoke(state["messages"])
    return {"messages": [response]}

graph = StateGraph(AgentState)
graph.add_node("think", think_node)
graph.add_node("analyze", analyze_node)
graph.set_entry_point("think")
graph.add_edge("think", "analyze")
graph.add_edge("analyze", END)
app = graph.compile()

# Run
await service.initialize()
result = await app.ainvoke({"messages": [HumanMessage(content="Research AI safety")]})
await service.close()
```

## ⚙️ Configuration Reference

### ModelConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `provider` | `"nvidia"` \| `"google"` | *required* | LLM provider |
| `model_name` | `str` | *required* | Model identifier (e.g. `"gemini-2.5-pro"`) |
| `temperature` | `float` | `0.7` | Sampling temperature (0.0 - 2.0) |
| `max_tokens` | `int` | `4096` | Max response tokens |
| `top_p` | `float` | `0.95` | Nucleus sampling |
| `context_window` | `int \| None` | `None` | Your token budget (enables trimming) |
| `rate_limit` | `RateLimitConfig` | `{}` | Rate limit settings |
| `extra_params` | `dict` | `{}` | Provider-specific params |

### RateLimitConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `requests_per_second` | `int \| None` | `None` | Max RPS (waits if exceeded) |
| `requests_per_minute` | `int \| None` | `None` | Max RPM (waits if exceeded) |
| `requests_per_day` | `int \| None` | `None` | Max RPD (**errors** if exceeded) |

### LLMConfig

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `nvidia_api_key` | `SecretStr` | from `$NVIDIA_API_KEY` | NVIDIA API key |
| `google_api_key` | `SecretStr` | from `$GOOGLE_API_KEY` | Google API key |
| `db_path` | `str` | `"data/llm_core.db"` | SQLite database path |
| `retry_attempts` | `int` | `3` | Max retry attempts on error |
| `retry_base_delay` | `float` | `1.0` | Base delay for exponential backoff |
| `safety_buffer_pct` | `float` | `0.10` | Token count safety buffer (10%) |

## 🛡️ Rate Limiting Behavior

The rate limiter uses a **rolling window** algorithm with SQLite persistence:

| Limit Type | When Exceeded | Behavior |
|-----------|--------------|----------|
| **Per-Second** | At limit | ⏳ Waits until the window rolls past |
| **Per-Minute** | At limit | ⏳ Waits until the window rolls past |
| **Per-Day** | At limit | ❌ Raises `DailyRateLimitExhaustedError` immediately |

**Key properties:**
- Persists across restarts (SQLite) — your agent remembers today's usage
- Multi-process safe — multiple agents share the same database
- Never sends excess requests — protects your IP from being blocked

### Example: Google Gemini 2.5 Pro

```python
ModelConfig(
    provider="google",
    model_name="gemini-2.5-pro",
    rate_limit=RateLimitConfig(
        requests_per_minute=15,
        requests_per_day=1500,
    ),
)
```

## ✂️ Context Window Trimming

When `context_window` is set, messages are automatically trimmed before sending:

- **System message** is always preserved
- **Newest messages** are kept, oldest are dropped
- A **10% safety buffer** is applied (configurable) to account for tokenizer differences
- If system + latest message exceeds the limit → raises `ContextWindowExceededError`

```python
ModelConfig(
    model_name="deepseek-ai/deepseek-v3.2",
    context_window=16000,  # Your budget: 16k tokens
    # Effective limit: 14,400 tokens (16k × 0.90)
)
```

## 🧪 NVIDIA DeepSeek Thinking Mode

For models that support thinking/reasoning (like DeepSeek):

```python
ModelConfig(
    provider="nvidia",
    model_name="deepseek-ai/deepseek-v3.2",
    extra_params={"chat_template_kwargs": {"thinking": True}},
)
```

The thinking content is:
- Automatically extracted from the response
- Stored in a **separate column** in the database (`thinking_content`)
- Accessible via: `LLMProvider.extract_thinking_content(response)`

## 📊 Request Logging

Every LLM call is logged to SQLite with:

| Column | Content |
|--------|---------|
| `agent_name` | Which agent made the call |
| `node_name` | Which LangGraph node |
| `provider` / `model_name` | Model info |
| `input_messages` | Full input (JSON) |
| `output_content` | Model response |
| `thinking_content` | Reasoning output (NULL if none) |
| `error` | Error details (NULL on success) |
| `timestamp` / `duration_seconds` | Timing info |

Query logs programmatically:

```python
logs = await service._db.get_request_logs(
    agent_name="researcher",
    node_name="analyze",
    limit=50,
)
```

## 🧪 Running Tests

```bash
cd "c:\Projects\Researcher Agent"
$env:PYTHONPATH = "c:\Projects\Researcher Agent"
python -m pytest tests/test_llm_core.py -v
```

All 43 tests run without API keys (fully mocked).

## 📋 Supported Models

### NVIDIA (via `langchain-nvidia-ai-endpoints`)
- `deepseek-ai/deepseek-v3.2` (with thinking support)
- `moonshotai/kimi-k2-instruct`
- Any model available on NVIDIA API Catalog

### Google AI Studio (via `langchain-google-genai`)
- `gemini-2.5-pro`
- `gemini-2.5-flash`
- Any Gemini model available on Google AI Studio
