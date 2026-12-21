# Equity Decision Support & Macro Regime App

Streamlit app for equity decision support, built on Yahoo Finance data:

- **🏆 Quality Screener** — ROIC, FCF / operating / net margins, margin trend, Net Debt / EBITDA → Quality Score (0–100), filters and fundamental drill-down charts.
- **🎯 Valuation & Timing** — Opportunity Score (PEG, P/E vs. true historical P/E, regression-channel Z-score, upside, RSI, Sharpe) and multi-period regression channels (default 5y / 3y / 1y / 6mo, configurable).
- **🧭 Macro Quadrants** — Gave-Darcet 4-quadrant regime (Equities/Oil vs. Gold/Bonds, 7-year moving average) for the United States, Eurozone and Global.
- **🤖 Sidebar AI agent** — local [Ollama](https://ollama.com) model with tool calling: screener snapshots, single-ticker analysis, macro regime, Yahoo news, price-move diagnosis, web search (DuckDuckGo via MCP), and session-only watchlist changes.

Stock universes: **Personal Watchlist** (editable, saved in `config/user_watchlist.json`), **S&P 100** and **Euro Stoxx 50** (scraped from Wikipedia, with local fallback).

---

## 1. Prerequisites

| Tool | Why | Install |
|---|---|---|
| [uv](https://docs.astral.sh/uv/) | Python & dependency manager (Python 3.14 is installed automatically) | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| [Ollama](https://ollama.com/download) | Local LLM server for the sidebar agent (optional: the screeners work without it) | Linux: `curl -fsSL https://ollama.com/install.sh \| sh` — macOS/Windows: installer from the website |

## 2. Install & run

```bash
cd financial-assistant-app
uv sync                         # creates .venv from uv.lock (app + MCP server + dev tools)
uv run streamlit run app.py     # then open http://localhost:8501
```

The first load of a universe fetches Yahoo Finance data (~15 s for the watchlist, ~25 s for the S&P 100); results are cached for 1 hour. Use **🔄 Refresh market data** in the sidebar to clear the cache.

## 3. AI agent setup (Ollama)

```bash
ollama serve                    # if Ollama is not already running as a service
ollama pull qwen3.5:4b          # recommended default
```

The app lists every installed model automatically and picks a good tool-calling model by default. Example models (choose according to your GPU memory — the model must fit in VRAM to stay fast):

| Model | Size on disk | VRAM | Notes |
|---|---|---|---|
| `qwen3.5:4b` | ~3.4 GB | 4 GB+ | **Recommended.** Best small model, tool calling + thinking (disabled by the app for speed) |
| `phi4-mini` | ~2.5 GB | 4 GB+ | Very reliable tool calling / structured output |
| `qwen3.5:2b` | ~2.7 GB | 3–4 GB | Faster, weaker reasoning |
| `llama3.2:3b` | ~2.0 GB | 3 GB+ | Safe fallback |
| `qwen3:8b` / `llama3.1:8b` | ~5 GB | 8 GB+ | Better answers if you have a larger GPU |
| `qwen3:14b` | ~9 GB | 12–16 GB | High quality, needs a big GPU |

```bash
ollama pull phi4-mini
ollama list                     # installed models
ollama ps                       # loaded models and GPU/CPU split
```

Models without tool support still work in **context-injection mode** (they answer from the screener data only, without tools or web search).

Agent settings (sidebar → *Agent settings*): context window (default 8K tokens — larger is slower on small GPUs) and max tool rounds per question.

### Example questions

- *Why has ASML been falling over the last 3 months?* → price performance, Yahoo news, web search, with sources
- *Which stocks are both high quality and attractively valued?*
- *What is the current macro regime in the Eurozone and what does it favour?*
- *Analyse MSFT.*
- *I only want to screen NVDA, ASML.AS and MC.PA for now.* → replaces the Personal Watchlist **for this session only** (sidebar shows **↩️ Restore** / **💾 Save**)

## 4. Web search (MCP)

The agent is an **MCP client**. Servers are declared in [`config/mcp_servers.json`](config/mcp_servers.json); the default one is [`duckduckgo-mcp-server`](https://pypi.org/project/duckduckgo-mcp-server/) (no API key). **It is already a project dependency — `uv sync` installs it, nothing else to do.**

- Toggle it with **🌐 Web search** in the sidebar; use *Agent settings → Restart MCP servers* after editing the config.
- Only search queries (company names, tickers, topics) leave your machine.
- DuckDuckGo has no official API: under heavy use it may temporarily return no results (bot protection). The agent then falls back on Yahoo Finance news.

To check the server manually:

```bash
uv run duckduckgo-mcp-server --help
```

To add another MCP server, add an entry under `servers` (command, args, env, `allowed_tools`, `fixed_args`, `tool_descriptions`, `max_result_chars`); its tools are exposed to the agent as `<server-key>_<tool>`.

## 5. Development

```bash
uv run pytest                               # test suite (offline, no network needed)
uv run ruff check . && uv run ruff format . # lint & format
uv add <package>                            # runtime dependency
uv add --dev <package>                      # dev dependency
```

Project layout and functional specifications: see [`CLAUDE.md`](CLAUDE.md).

## Configuration files

| File | Content |
|---|---|
| `config/watchlists.json` | Default personal watchlist + S&P 100 / Euro Stoxx 50 fallback snapshots |
| `config/user_watchlist.json` | Your saved watchlist (git-ignored, created from the UI) |
| `config/macro_proxies.json` | Yahoo Finance proxies per region (single currency per region) and quadrant asset guidance |
| `config/mcp_servers.json` | MCP servers available to the agent |

> Educational decision-support tool — not investment advice. Data: Yahoo Finance via `yfinance`.
