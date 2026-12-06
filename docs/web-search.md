# Controller 7.0: public web search

The original controller.py remains version 6.5. controller_v7.py is a separate experimental version with a registered web_search tool.

## Setup (Windows PowerShell)

From the repository directory, using the same Python environment and llama.cpp server as v6.5:

```powershell
python -m pip install -r requirements-v7.txt
python controller_v7.py
```

Use only one controller at a time (both default to port 8000). Open http://127.0.0.1:8000 as before. Review the existing workspace and toolchain configuration before starting.

DDGS is the default metasearch backend and does not require an API key. It can be rate limited or fail as external search engines change. Optional official Brave Search API backend (requires an account/key and may incur charges):

```powershell
$env:LOCAL_SEARCH_PROVIDER = "brave"
$env:BRAVE_SEARCH_API_KEY = "<your key>"
python controller_v7.py
```

Never commit real API keys. To switch back, set LOCAL_SEARCH_PROVIDER to ddgs.

## Behavior

Qwen chooses search queries, receives titles, URLs and bounded snippets, and synthesizes answers locally. It can refine queries and use retrieved information in its existing workflows. No hosted language model is used by this feature. Search terms do leave the local machine. Search returns snippets, not full-page browsing.

The controller limits requests to six uncached search attempts per user request, caches successful identical queries within that request, caps results at five, bounds text, validates URLs, and returns explicit failures. It instructs the model to cite sources and treat snippets as untrusted data. These prompt rules are not a security boundary; the inherited shell tools remain powerful and should run only in an isolated environment. Do not send secrets/private code in search queries.

## Suggested later acceptance checks

- Search for current Python documentation, citing actual source URLs.
- Ask a normal conceptual question; confirm no unnecessary search.
- Ask a question that needs multiple queries.
- Check a failed or missing backend and make sure no fabricated results appear.
- Run existing coding/build workflows to check for regressions.

This version is experimental: live search, model tool selection and end-to-end execution have not yet been validated.

Provider docs: https://pypi.org/project/ddgs/ and https://api-dashboard.search.brave.com/documentation/services/web-search
