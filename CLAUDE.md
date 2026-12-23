# Jurni

Jurni is an Agentic AI Travel planning and orchestration platform

## Project Goals
Build a reliable multi agent system that can research, plan and eventually execute travel itineraries


## Architecture principles

- use specialised agents with clearly defined responsibilities
- Prefer bounded autonomy over unrestricted agent behaviour 
- Validate structured inputs and outputs using Pydantic.
- Use deterministic Python logic for hard constraints
- Use LLMs for reasoning and subjectve evaluation
- Implement bounded retries and explicit stopping conditions
- never fabricate unverified information


## Development Guidelines

- Keep code modular and maintainable.
- Follow Python best practices (with type hints)
- Write tests for important functionality.
- Do not introduce unnecessary dependencies
- Explain significant architectural decisions before implementation
- Do not make major architecture changes without approval


