"""
Example: Basic usage of the LLM Core framework.

Demonstrates how to:
  1. Configure and initialize the LLM service
  2. Make a simple LLM call
  3. Use chat history
  4. Use structured output (Pydantic)
  5. Use tool calling

Prerequisites:
  - Set NVIDIA_API_KEY and/or GOOGLE_API_KEY in your .env file
  - pip install -r requirements.txt
"""

import asyncio
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from llm_core import LLMConfig, ModelConfig, RateLimitConfig, LLMService


# ---------------------------------------------------------------------------
# Example 1: Simple invocation with NVIDIA DeepSeek
# ---------------------------------------------------------------------------
async def example_simple_nvidia():
    """Simple call to NVIDIA DeepSeek model."""
    config = LLMConfig()  # Reads API keys from .env

    model = ModelConfig(
        provider="nvidia",
        model_name="deepseek-ai/deepseek-v3.2",
        temperature=1.0,
        top_p=0.95,
        max_tokens=8192,
        context_window=16000,  # Use ~16k of the model's context
        rate_limit=RateLimitConfig(requests_per_minute=10),
        extra_params={"chat_template_kwargs": {"thinking": True}},
    )

    service = LLMService(
        config=config,
        model_config=model,
        agent_name="example_agent",
        node_name="simple_call",
    )
    await service.initialize()

    try:
        response = await service.ainvoke([
            HumanMessage(content="Explain quantum computing in 2 sentences.")
        ])
        print(f"Response: {response.content}")

        # Check for thinking content
        from llm_core.providers import LLMProvider
        thinking = LLMProvider.extract_thinking_content(response)
        if thinking:
            print(f"\nThinking: {thinking}")
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# Example 2: Chat with history using Google Gemini
# ---------------------------------------------------------------------------
async def example_chat_with_history():
    """Multi-turn chat with Google Gemini using chat history."""
    config = LLMConfig()

    model = ModelConfig(
        provider="google",
        model_name="gemini-2.5-pro",
        temperature=0.7,
        max_tokens=4096,
        context_window=30000,
        rate_limit=RateLimitConfig(
            requests_per_minute=15,
            requests_per_day=1500,
        ),
    )

    service = LLMService(
        config=config,
        model_config=model,
        agent_name="example_agent",
        node_name="chat_node",
    )
    await service.initialize()

    try:
        service.enable_chat_history(
            system_message=SystemMessage(
                content="You are a helpful research assistant."
            )
        )

        reply1 = await service.chat("What is machine learning?")
        print(f"Reply 1: {reply1}")

        reply2 = await service.chat("How does it differ from deep learning?")
        print(f"Reply 2: {reply2}")
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# Example 3: Structured output with Pydantic
# ---------------------------------------------------------------------------
class ResearchSummary(BaseModel):
    """Structured output for a research summary."""
    title: str = Field(description="Title of the research topic")
    key_points: list[str] = Field(description="Key points about the topic")
    confidence: float = Field(
        description="Confidence score between 0 and 1",
        ge=0.0,
        le=1.0,
    )


async def example_structured_output():
    """Get structured output using a Pydantic schema."""
    config = LLMConfig()

    model = ModelConfig(
        provider="nvidia",
        model_name="moonshotai/kimi-k2-instruct",
        temperature=0.6,
        max_tokens=4096,
    )

    service = LLMService(
        config=config,
        model_config=model,
        agent_name="example_agent",
        node_name="structured_node",
    )
    await service.initialize()

    try:
        result = await service.ainvoke_structured(
            messages=[
                HumanMessage(
                    content="Summarize the key points about transformer neural networks."
                )
            ],
            schema=ResearchSummary,
        )
        print(f"Title: {result.title}")
        print(f"Points: {result.key_points}")
        print(f"Confidence: {result.confidence}")
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# Example 4: Tool calling
# ---------------------------------------------------------------------------
@tool
def search_database(query: str) -> str:
    """Search the research database for papers matching the query."""
    # Simulated search result
    return f"Found 3 papers related to: {query}"


@tool
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression."""
    try:
        result = eval(expression)  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error: {e}"


async def example_tool_calling():
    """Use tool calling with the LLM."""
    config = LLMConfig()

    model = ModelConfig(
        provider="google",
        model_name="gemini-2.5-pro",
        temperature=0.3,
        max_tokens=4096,
    )

    service = LLMService(
        config=config,
        model_config=model,
        agent_name="example_agent",
        node_name="tool_node",
    )
    await service.initialize()

    try:
        response = await service.ainvoke_with_tools(
            messages=[
                HumanMessage(
                    content="Search for papers about attention mechanisms "
                    "and calculate 15 * 42."
                )
            ],
            tools=[search_database, calculate],
        )
        print(f"Response: {response.content}")
        if response.tool_calls:
            print(f"Tool calls: {response.tool_calls}")
    finally:
        await service.close()


# ---------------------------------------------------------------------------
# Run all examples
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Example 1: Simple NVIDIA invocation")
    print("=" * 60)
    asyncio.run(example_simple_nvidia())

    print("\n" + "=" * 60)
    print("Example 2: Chat with history (Google Gemini)")
    print("=" * 60)
    asyncio.run(example_chat_with_history())

    print("\n" + "=" * 60)
    print("Example 3: Structured output")
    print("=" * 60)
    asyncio.run(example_structured_output())

    print("\n" + "=" * 60)
    print("Example 4: Tool calling")
    print("=" * 60)
    asyncio.run(example_tool_calling())
