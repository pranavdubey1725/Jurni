# Jurni

An agentic AI travel planning and orchestration platform.

## Overview

Jurni aims to simplify travel planning through specialised
AI agents that research destinations, discover attractions,
create itineraries and assist with travel execution.

## Tech Stack

- Python for orchestration
- [Groq](https://console.groq.com/docs) for LLM inference
- [Tavily](https://docs.tavily.com) for web search
- Pydantic for schemas and validation
- [uv](https://docs.astral.sh/uv/) for dependency management
- FastAPI (planned)

LangGraph and async execution are deferred until there is a concrete need.

## Setup

Requires Python 3.13 and uv.

1. Install dependencies:

   ```sh
   uv sync
   ```

2. Copy `.env.example` to `.env` and add your Groq and Tavily API keys.
   `.env` is ignored by git; never commit it.

Jurni is developed on the free tiers of both services. Check that your
accounts are on a free plan and that pay-as-you-go billing is disabled.

## Development

```sh
uv run ruff check .
uv run pytest
```

Ordinary test runs are offline. Integration tests call the real APIs and use
free-tier quota (one Tavily credit and one Groq request), so they are skipped
unless you ask for them:

```sh
uv run pytest tests/integration --run-integration -s
```

## Development Status

Currently developing the Research Agent. The project is configured, but the
agent is not implemented yet.