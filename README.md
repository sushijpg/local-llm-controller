# Local LLM Agent Controller

Experimental Python orchestration framework for a locally hosted Qwen model using a llama.cpp OpenAI-compatible endpoint and FastAPI. Developed iteratively with AI-assisted coding and testing.

## Architecture

Browser chat -> FastAPI controller -> local model -> structured tool calls -> filesystem and command execution -> tool results and verification state -> model.

Version 6.5 introduced a stateful agent loop, bounded context/history, recovery from malformed tool calls, Windows/MSVC and WSL command routing, process logging, revision-aware build/test/run tracking, and ZIP export. Earlier versions are retained as development snapshots.

## Running locally

Use Python 3.10+ on Windows, with WSL and Visual Studio developer tools as needed. Install dependencies with `pip install -r requirements.txt`. Start a compatible local llama.cpp server on `127.0.0.1:8080` with a tool-capable model and a 12288-token context. Review the configuration constants in `controller.py` (workspace, controller home, Visual Studio path and endpoint), create the workspace directory, then run `python controller.py` and open `http://127.0.0.1:8000`.

## Safety and limitations

This is a research prototype, not a secure sandbox. Model-directed shell commands execute with the user's privileges and may escape the workspace; use an isolated disposable environment, no sensitive files or credentials, and do not expose the HTTP service to other users. Historical snapshots contain machine-specific configuration. Model behavior and end-to-end functionality are not guaranteed. No model weight fine-tuning is claimed.

The example expression evaluator is an experimental generated output, not a proven successful benchmark; its original AST operator enum has a visibility-related compilation issue.

## Experimental v7: web search

`controller_v7.py` adds agent-selected public web searches using DDGS (default, no API key) or the optional Brave Search API. Qwen synthesizes the retrieved snippets locally. See [setup and limitations](docs/web-search.md). Install `requirements-v7.txt` before running the new controller. Version 6.5 remains available as a historical baseline. Live web-search validation is pending.

## Verified coding workflow (December 2026)

On Windows with a local Qwen model, v7 created a C binary search tree, compiled and ran it through WSL/GCC, diagnosed a heap-use-after-free with AddressSanitizer, and repaired the two-child deletion logic. A fresh follow-up session completed the repair and returned a clean sanitizer run. The resulting implementation also passed independent strict compiler checks, AddressSanitizer/UndefinedBehaviorSanitizer checks (leak detection unavailable in that environment), and 10,000 randomized insert/delete operations against a reference set.

A later recovery patch keeps the relevant tools available after malformed model JSON instead of forcing a file write. Controller self-checks and a mocked command-retry regression passed. The patch has not been retested against the live model; live search and broad end-to-end reliability remain unverified.
