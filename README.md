# Investment Decision Support & Macro Regime App

Streamlit app for equity decision support, built on Yahoo Finance data:

- **🏆 Quality Screener** — ROIC, FCF / operating / net margins, margin trend, Net Debt / EBITDA → Quality Score (0–100), filters and fundamental drill-down charts.
- **🎯 Valuation & Timing** — Opportunity Score (PEG, P/E vs. true historical P/E, regression-channel Z-score, upside, RSI, Sharpe) and multi-period regression channels (default 5y / 3y / 1y / 6mo, configurable).
- **💎 Stock Picking Quality/Value** — monthly DCA backtest without hindsight bias: at each date, the top 20 stocks of the S&P 100 *of that time* by Quality Score (by default: ROIC >= 15%, earnings growth >= 12%/year, net debt / EBITDA <= 2, P/E not above its 5-year median, PEG <= 1.5, at most 5% of the portfolio per stock once it holds 5) (computed only from the annual reports already filed — SEC EDGAR, see below) are bought when a stock dips below the -1 or -2 std band of its 3-year regression channel and its RSI turns back above 30, and sold when their Quality Score falls below 60 — vs. the same deposits in the S&P 500, with Interactive Brokers fees and the French flat tax. Universe, filters (ROIC, earnings growth, margins, debt), valuation filters (P/E vs its 5-year median, forward P/E, PEG), signal settings or your own selection can be changed in the tab or by asking the agent; value/drawdown chart, portfolio composition donuts, trade log and a recommendations table giving a green light to the stocks that meet every criterion today.
- **🧭 Macro Quadrants** — Gave-Darcet 4-quadrant regime (Equities/Oil vs. Gold/Bonds, 7-year moving average) for the United States, Eurozone and Global.
- **🛡️ Enhanced Brown Portfolio** — Harry Browne's Permanent Portfolio made regime-aware, in two zones: **United States** (US ETFs in dollars: Nasdaq-100 x2, S&P 500, gold, 10-year US Treasuries, world energy, T-bills; US regime) or **Global (EUR)** (UCITS ETFs a French investor buys in euros: MSCI ACWI, world government bonds hedged in euros, gold, world energy, euro overnight rate; Global regime, no leverage). Thousands of quadrant-based weightings (never gold and long bonds together; fixed or coordinate-driven weights rounded to 5% steps; gold with or without a 10-month trend filter and a 40% cap; monthly, quarterly, yearly, on-regime-change or target-move (≥ 5 / 10 pts) rebalancing) are backtested since 2007-2008 (incl. the 2008 crisis — younger ETFs are spliced onto long-history proxies, converted at EUR/USD or hedged with the short-rate gap) against the S&P 500 or the MSCI ACWI after trading costs and the French flat tax (adjustable sliders), and the best Calmar ratio gives today's recommended allocation.
- **🤖 Sidebar AI agent** — cloud model via [OpenRouter](https://openrouter.ai) (free models by default) with automatic fallback to a local [Ollama](https://ollama.com) model, with tool calling: screener snapshots, single-ticker analysis, macro regime, Yahoo news, price-move diagnosis, web search (DuckDuckGo via MCP), session-only watchlist changes, and the stock picking strategy (e.g. *"only the top 10 with ROIC > 15% and earnings growth > 12%/year"*, *"use the S&P 500"*, or your own list of stocks). You can also paste, drop or attach images (a chart, a screenshot of a statement) for the model to read.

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
uv run streamlit run portfolio_app.py   # Portfolio Tracker (personal, local database in data/;
                                        # euro prices from justETF by ISIN, Yahoo as fallback)
```

The first load of a universe fetches Yahoo Finance data (~15 s for the watchlist, ~25 s for the S&P 100); results are cached for 1 hour. Use **🔄 Refresh market data** in the sidebar to clear the cache.

### Historical fundamentals: SEC EDGAR (`SEC_USER_AGENT`)

The **💎 Stock Picking Quality/Value** tab picks, at each past date, the best quality stocks *as they were known at that date*. Yahoo Finance only keeps ~4 years of financial statements, so the app reads the full history (US companies, ~2009 onwards, with the real filing dates) from the free [SEC EDGAR API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces). No API key is needed, but the SEC requires every client to identify itself with a name and a contact e-mail ([fair access policy](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data)). Add it to your git-ignored `.env` file:

```bash
echo 'SEC_USER_AGENT=Your Name your.email@example.com' >> .env
```

- The value is sent only to `sec.gov`, as the HTTP `User-Agent` header (also accepted from the shell environment or `.streamlit/secrets.toml`).
- Without it, the tab falls back to Yahoo Finance fundamentals and its backtest window shrinks to ~4 years.
- Downloads are throttled below the SEC limit (10 requests/s) and cached on disk in `.cache/sec/` (git-ignored), with the scored history of each company (recomputed only when a new annual report is filed): the very first load takes ~4 minutes, later ones ~40 s (a few seconds once in Streamlit's cache).
- Past S&P 100 = the 100 largest market caps among the S&P 500 members of the time (Yahoo month-end close x SEC share count, brought onto Yahoo's split basis; companies that changed SEC identifier after a reorganisation, e.g. Google -> Alphabet, are linked in `config/stock_picking.json`).

## 3. AI agent setup

The sidebar **Provider** selector offers:

| Provider | Behaviour |
|---|---|
| **Auto** (default) | OpenRouter first; switches to local Ollama when credits/free quota are exhausted, the key is rejected, free models are overloaded or OpenRouter is unreachable. A badge shows which model answered. |
| **OpenRouter** | Cloud only. |
| **Ollama** | Local only (nothing leaves your machine except web-search queries). |

### 3a. OpenRouter (recommended: fast, stronger models)

1. Create an API key at <https://openrouter.ai/keys>.
2. Put it in a git-ignored `.env` file at the project root (loaded automatically at startup):

   ```bash
   echo 'OPENROUTER_API_KEY=sk-or-...' >> .env
   ```

   Alternatives: export `OPENROUTER_API_KEY` in your shell, or add it to `.streamlit/secrets.toml` (also git-ignored).

Defaults live in [`config/llm_providers.json`](config/llm_providers.json):

- **Default model:** `z-ai/glm-5.3:free` (strongest free tool-calling model at the time of writing). OpenRouter-side fallbacks: `nvidia/nemotron-3.5-super-vl:free`, then the `openrouter/free` router (picks any available free model).
- The sidebar lists the tool-capable models live (free ones only unless you untick *Agent settings → free models only*).
- Free models are rate-limited and sometimes overloaded; the app then falls back automatically.
- **Privacy:** with OpenRouter, your questions, the screener data and tool results are sent to OpenRouter and to the model host. Free endpoints may log prompts — check the privacy settings of your OpenRouter account.

### 3b. Ollama (local fallback or local-only mode)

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

Agent settings (sidebar → *Agent settings*): max tool rounds per question, free-models-only filter, Ollama context window (default 8K tokens — larger is slower on small GPUs) and whether the local model summarizes old messages.

**Images:** paste (Ctrl+V), drop or attach up to 4 images (PNG, JPEG, WebP, GIF) in the chat box — e.g. a chart or a screenshot of an annual report — and ask about them. The model needs image input: models marked 🖼️ in the OpenRouter list, or a local model with the *vision* capability such as `qwen3.5:4b`. If the chosen model cannot read images, the question is sent to `vision_model` (OpenRouter, default `google/gemma-4-31b-it:free`) or to an installed local vision model, and a notice says so. An image is sent only with its own question (later questions keep just its name and the answer), so it does not fill the context window. With OpenRouter, images leave your machine like the rest of the conversation.

**Conversation memory:** the history sent to the model is budgeted to the context window. When it gets too long, older messages are condensed into a running summary (by the cloud model), or simply dropped in local mode — summarizing with a 4B model on a small GPU can take minutes; enable it in the settings if your machine is fast enough.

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

### Contribution workflow

`main` is protected by a GitHub ruleset: no direct push, no force push, changes land through
a pull request once CI is green.

```bash
git config core.hooksPath .githooks          # once per clone: enable the local git hooks
git switch -c feat/my-change                 # work on a branch (feat/, fix/, chore/, docs/...)
git push -u origin feat/my-change            # then open a pull request on GitHub
```

- **Local hooks** (`.githooks/`): `pre-commit` blocks commits on `main`, staged dotenv files and,
  if [gitleaks](https://github.com/gitleaks/gitleaks) is installed, leaked secrets;
  `pre-push` blocks pushes to `main`.
- **CI** (`.github/workflows/ci.yml`, on every pull request): `ruff check`, `ruff format --check`,
  `pytest`, and a gitleaks scan of the full git history.

Project layout and functional specifications: see [`CLAUDE.md`](CLAUDE.md).

## Configuration files

| File | Content |
|---|---|
| `config/watchlists.json` | Default personal watchlist + S&P 100 / Euro Stoxx 50 fallback snapshots |
| `config/user_watchlist.json` | Your saved watchlist (git-ignored, created from the UI) |
| `config/macro_proxies.json` | Yahoo Finance proxies per region (single currency per region; long-history composites such as US + international stocks before ACWI) and quadrant asset guidance |
| `config/stock_picking.json` | Stock Picking Quality/Value: default quality pool, channel/RSI signal rules, monthly deposit, Interactive Brokers Tiered fees |
| `config/brown_portfolio.json` | Enhanced Brown Portfolio: shared grid (fixed & dynamic weights, 5% rounding step, rebalancing rules, default costs and tax) and one section per zone (ETFs and their backtest histories, per-quadrant priority/remainder templates, assets to avoid, benchmark, inflation series) |
| `config/mcp_servers.json` | MCP servers available to the agent |
| `config/llm_providers.json` | Default provider, OpenRouter default/fallback models, vision models, context and reasoning settings |

> Educational decision-support tool — not investment advice. Data: Yahoo Finance via `yfinance`; US CPI and euro-area HICP from [FRED](https://fred.stlouisfed.org/series/CPIAUCSL) (inflation curves of the Enhanced Brown Portfolio).
