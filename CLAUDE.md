# CLAUDE.md — Investment Decision Support & Macro Regime App

## Project Overview
This project industrializes an exploratory Jupyter Notebook (`finance.ipynb`) into a clean, modular, production-ready **Streamlit** web application for equity decision support.
All market and fundamental data are sourced exclusively from **Yahoo Finance (`yfinance`)**, with two approved exceptions: US CPI and euro-area HICP from **FRED** (public CSV, no API key), which Yahoo does not provide — used only to draw the inflation curves of the Enhanced Brown Portfolio; and historical US financial statements from **SEC EDGAR** (XBRL API, no key, `SEC_USER_AGENT` name + e-mail required by the SEC, set by the user in the git-ignored dotenv file) — used only to rebuild point-in-time Quality Scores and the past S&P 100 for the Stock Picking backtest (Yahoo keeps ~4 years of statements; without `SEC_USER_AGENT` the tab falls back to Yahoo). Third exception, **Portfolio Tracker only** (`portfolio_app.py`): current euro prices by ISIN from **justETF** (unofficial public JSON endpoints of its website, no key; only public ISINs are sent; cached 4h, failures not cached), with Yahoo Finance (converted to euros) as the fallback; backtests keep using Yahoo histories. The UI, codebase, comments, metric labels, and LLM system prompts must be written **entirely in English**.

The project environment, dependencies, and command execution are managed strictly with **`uv`** (`pyproject.toml` + `uv.lock`). Do not use raw `pip`, `venv`, or `requirements.txt`.

The application consists of five core analytical views and an interactive, tool-calling **Ollama AI Agent** in the sidebar:
1. **Quality Stock Screener** (Fundamental scoring, interactive filtering, and fundamental health charts).
2. **Valuation & Market Timing Screener** (Opportunity Score table and multi-period Linear Regression Channel plots).
3. **Stock Picking Quality/Value** (monthly DCA backtest without hindsight: the point-in-time top 20 S&P 100 stocks by Quality Score bought only below their 3-year regression channel's -1/-2 std band once the RSI turns back above 30, sold when their Quality Score falls below 60, vs. an S&P 500 DCA, with Interactive Brokers fees and French flat tax; strategy editable by the user and the agent).
4. **Macro Economic Quadrants** (Charles Gave & Didier Darcet 4-quadrant framework using Yahoo Finance market ratios across selectable regions).
5. **Enhanced Brown Portfolio** (quadrant-driven ETF allocation, United States (USD) or Global (EUR, UCITS ETFs): thousands of weightings and rebalancing rules simulated since ~2007-2008 after costs and French flat tax, compared with the S&P 500 / MSCI ACWI; the best Calmar ratio gives today's recommended allocation, in 5% steps).
6. **Sidebar AI Agent** (OpenRouter cloud models by default with automatic fallback to local Ollama, dynamic model selection, tool calling to query live ticker/macro data, web research through an MCP web-search server, and context-aware interpretation of current screeners).

---

## Tech Stack & Tooling
- **Package & Project Manager:** `uv` (Astral) — all dependencies declared in `pyproject.toml`, locked in `uv.lock`, and executed via `uv run`
- **Language:** Python 3.14 (pinned in `.python-version`)
- **Frontend:** Streamlit (wide layout, English UI, `st.tabs` or `st.navigation`)
- **Data & Quant:** `yfinance`, `pandas`, `numpy`, `scikit-learn` (`LinearRegression`), `lxml`, `requests` (for index constituent scraping and the FRED CPI CSV)
- **Visualization:** `plotly` (preferred for responsive interactive charts in Streamlit; maintain visual parity with `finance.ipynb` color schemes and statistical bands)
- **Cloud LLM (default):** OpenRouter through the `openai` SDK (OpenAI-compatible API, `base_url=https://openrouter.ai/api/v1`), API key from `OPENROUTER_API_KEY` (environment, git-ignored local dotenv file loaded with `python-dotenv`, or Streamlit secrets). Default model: best free tool-calling model, configured in `config/llm_providers.json`
- **Local LLM / Agent (fallback):** `ollama` official Python SDK (supporting `chat(..., tools=..., stream=True)`) connecting to `http://localhost:11434`
- **MCP (Model Context Protocol):** official `mcp` Python SDK (stdio client); default web-search server `duckduckgo-mcp-server` (no API key), installed as a project dependency
- **Code Quality & Tests:** `pytest`, `ruff` (linting & formatting), strict type hints (`typing`, `dataclasses`, or `pydantic`)

---

## Target Architecture
Maintain strict separation between data acquisition, financial calculations, visualization, LLM tool orchestration, and Streamlit UI components:

```text
.
├── CLAUDE.md
├── .python-version
├── pyproject.toml
├── uv.lock
├── app.py                          # Streamlit entrypoint, global config, sidebar (universe + Ollama agent)
├── portfolio_app.py                # Second entrypoint: Portfolio Tracker (personal investments, local SQLite)
├── data/                           # git-ignored: Portfolio Tracker database (personal data, never committed)
├── config/
│   ├── watchlists.json             # Custom watchlist (ported from finance.ipynb) + fallback index lists
│   ├── macro_proxies.json          # Yahoo Finance tickers per region for Gave-Darcet quadrants
│   ├── stock_picking.json          # Stock Picking: default quality pool, signal rules, IBKR fees
│   ├── brown_portfolio.json        # Enhanced Brown Portfolio: shared grid + one section per zone
│   ├── portfolio_defaults.json     # Portfolio Tracker: default sleeves/weights, instruments, legacy labels
│   ├── mcp_servers.json            # MCP servers exposed to the agent (DuckDuckGo web search by default)
│   └── llm_providers.json          # Default provider, OpenRouter default/fallback models, limits
├── src/
│   ├── data/
│   │   ├── yf_client.py            # Cached yfinance fetchers, batching/retry logic, MultiIndex cleanup
│   │   ├── fred_client.py          # Cached FRED CSV fetcher (US CPI, euro-area HICP)
│   │   ├── justetf_client.py       # justETF euro quotes/history by ISIN (Portfolio Tracker only)
│   │   ├── composite.py            # Composite series: blend, splice, EUR conversion, FX hedge
│   │   ├── sec_client.py           # SEC EDGAR XBRL facts & share-count frames (throttled, disk cache)
│   │   ├── index_history.py        # Point-in-time S&P 500 membership (Wikipedia list + changes)
│   │   ├── universes.py            # Auto-fetchers for S&P 100 & Euro Stoxx 50 + Personal Watchlist
│   │   └── parsers.py              # Resilient financial statement row extractors
│   ├── analytics/
│   │   ├── quality.py              # Quality Score logic + fundamental metrics + user filter engine
│   │   ├── opportunity.py          # Opportunity Score table logic + linear regression channel math
│   │   ├── macro_quadrants.py      # Gave-Darcet 4-quadrant market-ratio calculations & regime detection
│   │   ├── stock_picking.py        # Quality/Value stock picking: signals, fees, DCA backtest with sales
│   │   ├── quality_history.py      # Point-in-time Quality Scores, past S&P 100, daily eligibility
│   │   ├── picking_strategy.py     # Strategy settings (agent-editable), data plans per universe
│   │   └── brown.py                # Enhanced Brown Portfolio: strategy grid, monthly backtest, ranking
│   ├── portfolio/
│   │   ├── db.py                   # Portfolio Tracker SQLite store: sleeves, instruments, accounts, transactions
│   │   ├── importer.py             # One-off import of the former Google Sheets (.xlsx exports)
│   │   ├── analytics.py            # Positions (average cost), sleeve flows & XIRR, allocation, dynamic DCA
│   │   ├── snapshot.py             # Today's portfolio (prices, positions, sleeve values), shared by pages & agent
│   │   ├── brown_sleeve.py         # Enhanced Brown sleeve: ETFs mapped to Brown assets, DCA split
│   │   ├── benchmark.py            # Sleeve vs index funds bought/sold with the same money (shadow paths)
│   │   ├── dca_backtest.py         # Backtest fixed vs dynamic DCA on sleeve proxies, bootstrap projections
│   │   └── prices.py               # Latest euro prices: justETF by ISIN, Yahoo fallback (FX-converted)
│   ├── charts/
│   │   ├── quality_plots.py        # FCF vs Net Income, Historical ROIC, Price vs Net Income
│   │   ├── timing_plots.py         # Multi-period (10y, 3y, 1y, 6mo) 2x2 Regression Channels + MA200
│   │   ├── quadrant_plots.py       # 2D Gave-Darcet Quadrant scatter/trajectory + ratio trend charts
│   │   ├── picking_plots.py        # Stock picking value/drawdown paths, composition donuts
│   │   └── brown_plots.py          # Equity/drawdown/regime strip, strategy cloud, quadrant weights
│   ├── agent/
│   │   ├── ollama_client.py        # Model discovery (/api/tags), tool-calling loop, streaming, fallback
│   │   ├── openrouter_client.py    # OpenRouter client exposed through the Ollama chat interface, error kinds
│   │   ├── memory.py               # Context-window budget + running summary of older chat messages
│   │   ├── vision.py               # Images in the chat: resize, history placeholder, vision model routing
│   │   ├── mcp_client.py           # MCP stdio client: discovers server tools, converts & executes them
│   │   ├── prompts.py              # System prompts (tool mode / context-injection mode)
│   │   ├── picking_tools.py        # Stock picking strategy tools (read/change strategy, pool, screen)
│   │   ├── portfolio_tools.py      # Portfolio Tracker agent: reference names + transaction proposals
│   │   └── tools.py                # Python tools exposed to the LLM (quality, timing, macro, news, performance)
│   └── ui/
│       ├── common.py               # Shared UI helpers (progress batches, styled tables, stock picker)
│       ├── agent_chat.py           # Agent chat panel shared by both apps (providers, models, memory, images)
│       ├── tab_quality.py          # Tab 1: Quality Screener + interactive filters + drill-down charts
│       ├── tab_opportunity.py      # Tab 2: Opportunity Screener + Multi-period Regression Channel plot
│       ├── tab_picking.py          # Tab 3: Stock Picking Quality/Value (DCA backtest vs S&P 500)
│       ├── tab_quadrants.py        # Tab 4: Multi-region Gave-Darcet Macro Quadrants
│       ├── tab_brown.py            # Tab 5: Enhanced Brown Portfolio simulation & recommendation
│       ├── portfolio/              # Portfolio Tracker pages + agent.py (bookkeeping chat, approval card)
│       └── sidebar.py              # Universe selector + the main app's agent (spec for agent_chat)
└── tests/
    ├── test_quality.py
    ├── test_opportunity.py
    ├── test_macro_quadrants.py
    ├── test_stock_picking.py       # Stock picking engine (signals, IBKR fees, DCA) & charts
    ├── test_quality_history.py     # Point-in-time scores, S&P history, sell rule, settings
    ├── test_brown*.py               # Brown engine & charts (synthetic markets)
    ├── test_composite.py           # Composite series (blend, splice, FX, hedge, bad ticks)
    ├── test_portfolio_*.py         # Portfolio Tracker database, import, prices, calculations, benchmark
    └── test_agent_*.py             # Agent tools, Ollama loop, MCP client, portfolio agent (offline)
```

---

## Stock Universes (Baskets)
Provide a selector in the sidebar allowing the user to run screeners on:
1. **Personal Watchlist:** Port the default ~41 US/Asia/Europe tickers from `finance.ipynb` (stored in `config/watchlists.json`) and allow adding/removing custom tickers in the UI.
2. **S&P 100:** Automatically fetch current constituents (e.g., scraping Wikipedia's S&P 100 table via `requests` with a custom `User-Agent` + `pandas.read_html`, converting `.` to `-` for Yahoo tickers like `BRK-B`).
3. **Euro Stoxx 50:** Automatically fetch current constituents and map exchange suffixes accurately to Yahoo Finance conventions (`.PA` Paris, `.DE` Xetra, `.AS` Amsterdam, `.MI` Milan, `.MC` Madrid, `.BR` Brussels, `.HE` Helsinki).
- **Resilience:** Cache constituent lists for 24h (`@st.cache_data(ttl=86400)`) and maintain a local fallback snapshot in `config/watchlists.json` in case scraping fails or Wikipedia markup changes.

---

## Detailed Functional Specifications

### 1. Tab 1 — Quality Stock Screener (`quality.py` & `tab_quality.py`)
**Scope Note:** Do **NOT** implement the legacy `Swedish Scorecard` from `finance.ipynb`. Keep only the **Quality Score** philosophy, enriched with Net Margin and interactive filtering.

- **Computed Metrics:**
  - `FCF Margin (%)`: `(Free Cash Flow / Total Revenue) * 100` (fallback: `Operating Cash Flow + Capital Expenditure` when `Free Cash Flow` row is missing).
  - `Operating Margin (%)`: from `info['operatingMargins']` (with income statement fallback `Operating Income / Total Revenue`).
  - `Net Margin (%)`: `profitMargins` from `info` (fallback: `Net Income / Total Revenue`).
  - `Margin Trend`: Latest quarterly operating margin minus mean of previous 3 quarters (percentage points).
  - `ROIC (%)`: Return on Invested Capital. Guard carefully against near-zero, negative, or missing Invested Capital / financial-sector balance sheets (return `np.nan` instead of distorted outliers).
  - `Net Debt / EBITDA`: `(Total Debt - Cash & Cash Equivalents) / EBITDA` (negative value = Net Cash position). If `EBITDA` is missing or `<= 0` (common for banks/insurers like AXA or BlackRock), set to `np.nan` rather than dividing by `1`.
- **Quality Score (0–100):**
  - Profitability (`ROIC`): `> 25%` (+30), `> 15%` (+20), `> 8%` (+10).
  - Cash Generation (`FCF Margin`): `> 20%` (+30), `> 10%` (+15).
  - Moat / Pricing Power (`Operating Margin` & `Net Margin`): `Op Margin > 30%` (+20), `> 15%` (+10) — surface `Net Margin (%)` alongside it in the table and filters.
  - Balance Sheet (`Net Debt / EBITDA`): `< 0` Net Cash (+20), `< 1.5x` (+10).
- **Interactive User Filters:**
  - Provide clean UI sliders / numeric inputs above the table (e.g., *Min Quality Score*, *Min ROIC %*, *Min Net Margin %*, *Min Operating Margin %*, *Min FCF Margin %*, *Max Net Debt / EBITDA*, and a toggle to hide/include tickers with `N/A` debt metrics).
- **Styled Table & Drill-Down Charts:**
  - Render the filtered dataframe sorted by `Quality Score` descending with fixed-bound color gradients (`RdYlGn` / `RdYlGn_r`).
  - When the user selects a ticker from the table, display its fundamental charts:
    1. **Financial Health:** Annual Free Cash Flow (bars) vs. Net Income (line).
    2. **ROIC History:** Multi-year chronological ROIC (%) curve.
    3. **Price vs. Net Income (10y):** Dual-axis price line vs. annual Net Income bars.

### 2. Tab 2 — Undervalued / Market Timing Screener (`opportunity.py` & `tab_opportunity.py`)
**Scope Note:** Port **only** the `Opportunity Score` screener table (`scan_timing_final` logic) and the **Multi-period Linear Regression Channel plot** (`plot_regression_canal_multi`). Leave `compute_peg_ratio`, `plot_price_vs_intrinsic_value`, and `plot_stock_and_volume` out of scope for now.

- **Screener Table Metrics (`Opportunity Score`):**
  - **Trend (3y):** Linear regression slope on 3-year daily close prices (`Uptrend 🟢` if slope `>= 0`, `Downtrend 🔴` if slope `< 0`) and annualized regression CAGR (`3y Hist. Growth %`).
  - **Z-Score (3y):** `(Current Price - Current 3y Regression Value) / Residual StdDev`.
  - **Upside Potential (%):** Percentage distance from current price to the 5-year regression `+2 std` upper band (`dist_upper_2std`).
  - **RSI (14d)** and **Sharpe Ratio (3y)** (configurable annualized risk-free rate in UI, default `4.0%`).
  - **Valuation Multiples:** `PEG Ratio` (from Yahoo `pegRatio`, fallback `1.5` if missing or `> 3`), `Trailing P/E`, `Forward P/E`, `3y Median Hist. P/E`, `5y Median Hist. P/E` (using historical closes divided by current `trailingEps` as in `scan_timing_final`), and `YoY Net Income Growth (%)` (latest quarter YoY with annual fallback).
  - **Opportunity Score (0–100):** Exact scoring & safety penalty rules from `scan_timing_final` (combining PEG + Z-score bonus, 3y/5y P/E discount, and upside/growth potential; applying multipliers/penalties for bubble P/Es `>= 30` and `> 50`, RSI outside `[30, 70)`, Sharpe `< 0.4`, and `0.2x` penalty on negative 3y trend).
- **Interactive Visualization:**
  - On selecting any ticker, render the **Multi-Period Regression Channel Grid** (default `5y`, `3y`, `1y`, `6mo`; the user can pick 1–4 periods among `10y`…`1mo`) showing Close Price, `MA200`, Linear Regression Trendline (with annualized CAGR % in legend), and `+/- 1 std` and `+/- 2 std` deviation bands.

### 3. Tab 3 — Stock Picking Quality/Value (`stock_picking.py`, `quality_history.py`, `picking_strategy.py` & `tab_picking.py`)
Monthly DCA backtest: quality stocks bought only on dips vs. a passive S&P 500 DCA (`config/stock_picking.json`), **without hindsight bias** by default.
- **Default selection (`quality_top`):** each day, the buy candidates are the **top 20** stocks of the **point-in-time S&P 100** ranked by Quality Score (then ROIC) with Quality Score **>= 60**, **ROIC >= 15%**, **earnings growth >= 12%/yr**, **net debt / EBITDA <= 2**, **P/E <= its 5-year median** and **PEG <= 1.5** (all filters applied before the ranking; defaults in `config/stock_picking.json`), using only the annual reports filed by then. Past S&P 100 = the 100 largest S&P 500 members by market cap at the previous month-end (S&P 500 membership rebuilt from Wikipedia's current list + "Historical components" changes table; market cap = Yahoo month-end close x EDGAR share count — diluted, else basic, else cover page; predecessor CIKs linked in config; today's Yahoo count if none — put on Yahoo's split basis, public 45 days after the quarter). Quality Score = the screener's formula on Yahoo-like annual statements rebuilt from SEC EDGAR 10-K facts, usable the day after the filing (restatements as filed later); banks/insurers (GICS sub-industry) have no ROIC/leverage score. Default period = the longest possible (from the month where >= 80% of the universe has a filed report, ~2010).
- **Sell rule:** a held line is sold in full at the next close once its known Quality Score falls below the threshold (60); flat tax on the realised gain net of carried-forward losses. A stock leaving the top 20 but still >= 60 is kept, not reinforced. A line whose quote disappears is sold at its last close.
- **Other settings (UI and agent, session only):** universe `sp100` / `sp500` (point in time) / `eurostoxx50` (today's members, Yahoo data); top N (1-50); min Quality Score; optional entry filters (min ROIC, min earnings growth = net income CAGR over ~4 years, min operating / net / FCF margin, max net debt / EBITDA); optional valuation filters, applied like every filter before ranking the top N (max P/E vs its 5-year median — point in time in the backtest: month-end market cap / latest annual net income, sp100/sp500 with EDGAR; max forward P/E and max PEG — Yahoo analyst estimates, today's recommendations only, ignored by the backtest with a UI note; also apply to the manual pool); RSI turn-up level; channel length (1-5 years); monthly deposit; max weight per stock (default 30%); *Restore default strategy* button. **Manual mode:** the user's own pool (default AAPL, GOOGL, NVDA, AMZN, META, MSFT, AVGO, V, MA, BKNG; multiselect, typed Yahoo tickers accepted), free history (period slider, default 10 years, hindsight-bias warning), same sell rule once scores exist.
- **Without `SEC_USER_AGENT`** (or for non-US stocks): Yahoo's ~4 annual statements, each assumed public 90 days after the fiscal year-end, and today's index members (survivorship bias, stated in the UI).
- **Buy rules:** every month a fixed deposit (default $1,000). Passive: buy the S&P 500 (`SPY`, treated as accumulating). Active (one strategy per band): a candidate is a buy when its adjusted close is at or below the lower **-1 std** (resp. **-2 std**) band of the trailing **3-year** linear regression channel (756 trading days, same maths as Tab 2, recomputed daily with past prices only) **and** its RSI (14d, simple means) crosses back above **30** (falling-knife guard). Executed at the next close, water-filled towards equal weights, a buy never taking a line above **5%** of the portfolio value once it holds 5 lines (`cap_from_lines`; no cap before) (`max_position_weight`, editable 5-100% by the user and the agent; the cash that cannot be placed waits; a line grown above the cap by its own rise is kept, not reinforced); fractional shares. Cash waiting for a signal earns `BIL` (taxed).
- **Frictions:** Interactive Brokers Pro **Tiered** fees (monthly volume tiers, min/max per order, pass-through third-party fees; EUR schedule for non-USD stocks, plus an FX conversion fee); dividends paid in cash on the ex-date net of the French flat tax (UI slider, default 31.4%); realised gains taxed on sales (losses carried forward); values are liquidation values.
- **UI:** strategy controls and a one-line strategy summary; data-source notes; period slider; KPI row and scorecard (value if sold, deposited, gain before/after tax, XIRR, time-weighted max drawdown, cash waiting, buys, sells, fees, taxes); value/drawdown chart (Tab 5 style); composition donuts (colour per ticker, small lines folded into "Other") with a detail table; trade log (buys and sells with realised gain and tax); a **recommendations table** (no simulation logic): the top N today with channel position, RSI, P/E, P/E vs 5y median, forward P/E, PEG and quality metrics, and a green light 🟢 when every criterion is met today (valuation gates, price at or below a lower band, RSI above the threshold), 🟠 below a band with RSI still low, ⚪ above the band, 🔴 too expensive, ⚫ valuation unknown.

### 4. Tab 4 — Macro Quadrants: Charles Gave & Didier Darcet (`macro_quadrants.py` & `tab_quadrants.py`)
Implement a Yahoo Finance market-price-based version of the Gave-Darcet 4-quadrant macroeconomic framework, with a **Region Selector** (`United States`, `Eurozone`, `Global`).

- **Theoretical Axes (Market-Implied Ratios):**
  - **Growth / Energy Efficiency Axis (X-axis):** Equity Index divided by Gold (or Energy/Gold proxy). Rising ratio (above its 7-month / 200-day moving average or positive YoY momentum) signals productive growth; falling ratio signals economic contraction / loss of real purchasing power.
  - **Inflation / Currency Debasement Axis (Y-axis):** Gold (or Commodity Index) divided by Long-Term Sovereign Bonds (total-return bond ETF proxy). Rising ratio signals inflationary pressure; falling ratio signals disinflation/deflation.
- **Regional Yahoo Finance Proxies (configurable in `config/macro_proxies.json`):**
  - *United States:* Equities = `SPY` (or `^GSPC`), Oil = `CL=F` (WTI front-month future, tracks the oil price without USO's roll costs; fallback `USO`), Gold = `GC=F` (fallback `GLD`), Sovereign Bonds = `VFITX` (Vanguard Intermediate-Term Treasury fund, since 1991; fallback `IEF`). These long-history proxies start the quadrant (7-year MA) in 2007, so the Enhanced Brown backtest covers 2008.
  - *Eurozone:* Equities = `^STOXX50E` (or `FEZ` / `EZU`), Sovereign Bonds = European Govt Bond ETF available on Yahoo (e.g., `IBGL.L` / `XGLE.DE` with clean fallback), Gold in EUR = `GC=F` adjusted by `EURUSD=X`.
  - *Global:* Equities = 50% `SPY` + 50% `VGTSX` spliced into `ACWI` (composite, so the 7-year MA starts in 2007), Oil = `CL=F`, Gold = `GC=F`, Bonds = 40% `VFITX` + 60% `PFORX` (USD-hedged world government bonds). A proxy may be a composite series (`src/data/composite.py`: blend / splice of same-currency tickers).
- **The 4 Quadrants & Asset Allocation Guidance:**
  1. **Disinflationary Boom** (Growth `+`, Inflation `-`) -> Structural bull market: Growth & Quality Equities.
  2. **Inflationary Boom** (Growth `+`, Inflation `+`) -> Cyclical Equities, Value, Commodities, Industrial Producers.
  3. **Inflationary Bust / Stagflation** (Growth `-`, Inflation `+`) -> Gold, Cash, Short-duration T-Bills, Defensive Energy.
  4. **Deflationary Bust** (Growth `-`, Inflation `-`) -> Long-Term Sovereign Bonds, Cash, Ultra-Quality Net-Cash Equities.
- **Visualizations:**
  - A **2D Quadrant Phase Chart** plotting the last 12–36 months trail (monthly points) with the current month highlighted, clearly showing regime transitions.
  - Time-series subplots of the two underlying ratios vs. their moving averages, plus a concise summary card stating the **Current Regime** and favored asset classes.

### 5. Tab 5 — Enhanced Brown Portfolio (`brown.py` & `tab_brown.py`)
Harry Browne's Permanent Portfolio (stocks / long bonds / gold / cash, 25% each) made regime-aware with the Gave-Darcet quadrant of Tab 4 (read point-in-time at each month-end; window from ~2007, incl. the 2008 crisis). A **zone selector** picks one of two portfolios (`config/brown_portfolio.json`: shared grid + one section per zone):
- **United States (default, USD):** United States regime; Nasdaq-100 x2 (`QLD`), S&P 500 (`SPY`), Gold (`GLD`), US Treasuries 7-10y (`IEF`, the 10-year note), MSCI World Energy (`IXC`), T-Bills (`BIL`); benchmark S&P 500; US CPI.
- **Global (EUR):** Global regime; UCITS ETFs bought in euros on Xetra — MSCI ACWI (`IUSQ.DE`), world government bonds hedged in EUR (`DBZB.DE`), gold (`4GLD.DE`), MSCI World Energy (`XDW0.DE`), euro overnight rate (`XEON.DE`) as cash; **no Nasdaq x2**; benchmark MSCI ACWI in EUR; euro-area HICP. Before an ETF was listed the backtest chains its proxy's returns (`history` composite: USD funds converted at `EURUSD=X`; the USD-hedged bond blend 40% `VFITX` + 60% `PFORX` made EUR-hedged with the `XEON.DE` − `BIL` short-rate gap); starts January 2008 (first euro cash fund on Yahoo). One-day bad ticks (a jump undone the next day, e.g. `EURUSD=X` in 2008) are ignored. The same templates as the US version, the Nasdaq x2 sleeve replaced by world equities (disinflationary boom: priority equities + hedged bonds).
- **User rules (hard constraints, validated at config load and in tests):**
  - Never gold and long bonds at the same time; never 100% in one asset; never less than 5% on a held asset (`min_weight`: smaller lines are dropped and their weight is redistributed pro rata to the other held assets, except a capped Nasdaq x2).
  - Every target weight is a multiple of 5% (`weight_step`; largest-remainder rounding after the floor, so the allocation is easy to apply; exclusions, floor and caps survive the rounding).
- **Gold rules (`gold_rules`, crossed with the whole grid so the backtest decides):** optional **trend filter** (no gold while its month-end close is below the mean of its last 10 month-end closes, whole gold history, read point-in-time like the quadrant) and gold **cap** (none / 40% of the portfolio; a 25% cap was tested and lost in both zones, so it was dropped); gold taken out goes to the other held assets pro rata (never to a capped Nasdaq x2; gold at its cap gets nothing from the floor). The UI compares the best strategy of each gold rule and states today's gold trend.
  - Disinflationary boom → priority Nasdaq-100 x2 (+ S&P 500 / long bonds), no cash, no gold.
  - Inflationary boom → priority Gold / equities mix, equities = S&P 500 with at most 10% of the portfolio in Nasdaq-100 x2 (taken from the S&P 500; 0/5/10% tested by the grid) (+ energy, a little cash), no long bonds.
  - Inflationary bust → priority World Energy / T-bills mix (+ gold), no long bonds, no Nasdaq x2.
  - Deflationary bust → priority long bonds (+ cash, a little S&P 500), no gold, no Nasdaq x2, no energy.
- **Strategy grid:** each quadrant has a priority sleeve and a remainder sleeve (fixed relative weights). Two weighting types: *fixed* (priority share per quadrant in {40, 55, 70, 85}%) and *dynamic* (the share grows from a minimum {30, 45}% near the axes to a maximum {70, 85}% deep in the quadrant's corner, corner intensity = `tanh(|X|/s)·tanh(|Y|/s)`, s in {10, 20, 30}%). Both are crossed with the two-asset priority splits ({30, 50, 70}% first asset), the inflationary-boom Nasdaq-100 x2 weight ({0, 5, 10}% of the portfolio, capped at 10%) and the rebalancing rule (every month, every 3 months at calendar quarter-ends, once a year in December, on quadrant change, or when one asset's target weight has moved by 5 / 10 points of the portfolio or more since the last trade — small moves accumulate). Quadrants never observed in the window keep the middle grid value (identical paths are not duplicated).
- **Backtest (life-insurance defaults, CTO possible):** the regime read at month-end *t* sets the targets for month *t+1*; trades only on the rule's rebalancing dates, paying a cost on every traded amount (UI slider, default 0.1% as on a life-insurance contract; ~0.5% on a CTO: brokerage + FX + spread). French flat tax (UI slider, default 0% on a life-insurance contract; 31.4% on a CTO) on realised gains only — ETFs are treated as accumulating, so dividends are reinvested in the fund and nothing is taxed before a sale (average cost basis, losses carried forward). Values are liquidation values (tax on unrealised gains deducted) for strategies and references alike; vectorised over all strategies.
- **Selection:** winner = max **Calmar** (CAGR / |max drawdown|) by default (`objective` in `brown_portfolio.json`, shared with the Portfolio Tracker), or max **CAGR** (UI choice), in-sample (the UI states it overstates future returns). References: S&P 500 bought once and held, classic Brown 25x4 rebalanced once a year.
- **UI:** tax and cost sliders (defaults from `brown_portfolio.json`, also used by the Portfolio Tracker's Brown DCA detail, so both apps recommend the same allocation); today's quadrant + target allocation (winner weights for the latest daily quadrant and coordinates, assets to avoid, winning rule and next trade date), scorecard vs S&P 500 (incl. costs and taxes paid), value/drawdown/regime-strip chart (with US inflation as a dashed purchasing-power curve; omitted if FRED is unreachable), best strategy per weighting type x rebalancing rule, winner weights by quadrant (dynamic: near the axes vs in the corner), strategy cloud (CAGR vs max drawdown, coloured by Calmar, shape = weighting type).

### 6. Sidebar — Interactive AI Agent with Tool Calling (`sidebar.py`, `ollama_client.py`, `openrouter_client.py`, `tools.py`)
Build a persistent assistant in `st.sidebar`:
- **Provider Selector:** `Auto` (default: OpenRouter, then local Ollama), `OpenRouter` only, or `Ollama` only. In `Auto`, fail over to the selected local model when OpenRouter reports exhausted credits/free quota (402/429), a rejected key (401/403), an overloaded/degraded upstream provider (including the generic 400 "Provider returned error" returned after OpenRouter's own fallbacks) or a network failure; notify the user and show a badge with the model that actually answered. OpenRouter-side fallback models (`models` array, max 3) are configured in `config/llm_providers.json`. Cloud model list: live `GET /api/v1/models`, tool-capable (free only by default), config default first.
- **Conversation Memory:** budget the history to the active context window; condense older messages into a running summary (cloud model), or drop them in local mode unless the user enables local summarization.
- **Investor persona:** the system prompt makes the agent a long-term quality/value investor (buy quality businesses at a fair price, hold for the long term), proactive with Yahoo Finance tools, with strict inline source citations.
- **Model Selector:** Query `ollama.list()` (or `GET http://localhost:11434/api/tags`) dynamically so the user can pick any locally installed open-source model (e.g., `qwen2.5`, `llama3.1`, `mistral-nemo`). If Ollama is unreachable, show a clean status badge and setup hint without crashing the app.
- **Tool Calling + Result Interpretation:**
  - Implement an agentic tool-calling loop using Ollama's `tools` API so the LLM can autonomously invoke Python functions and interpret their outputs in plain English:
    - `get_current_screener_snapshot(view, top_n, filters)`: Returns the active Quality or Opportunity dataframe summary currently in session state.
    - `analyze_single_ticker(ticker)`: Computes on-the-fly Quality Score + Opportunity Score + Regression Z-Score for any Yahoo Finance ticker (even outside the current basket).
    - `get_macro_regime(region)`: Returns the current Gave-Darcet quadrant, ratio slopes, and historical context for a requested region.
    - `cross_reference_quality_and_value(min_quality, min_opportunity)`: Intersects both screeners to find high-quality stocks trading at an attractive opportunity score, contextualized against the current macro quadrant.
    - `get_ticker_news(ticker, limit)`: Latest Yahoo Finance news headlines for a ticker (title, publisher, date, summary, URL).
    - `update_session_watchlist(action, tickers)`: Overrides the Personal Watchlist **for the current session only** (`replace` / `add` / `remove` / `reset`, tickers validated on Yahoo). The app then switches to the Personal Watchlist and reloads the screeners; the sidebar offers *Restore* (saved list) and *Save* (persist). A `?` tooltip on the basket selector tells the user about this capability.
    - `get_stock_picking_strategy()`: Current Stock Picking strategy, the changeable settings, filter examples and the last backtest results. For any question about that tab the agent calls it and tells the user it can change the strategy, with 2-3 filter examples (or a manual selection).
    - `update_stock_picking_strategy(reset, mode, universe, top_n, min_quality_score, min_roic, min_earnings_growth, min_operating_margin, min_net_margin, min_fcf_margin, max_net_debt_ebitda, max_pe_vs_median, max_forward_pe, max_peg, clear_filters, rsi_threshold, channel_years, monthly_contribution, max_weight_pct)`: Changes the strategy **for the current session only** (unspecified settings kept, changes chain within a turn); the tab re-runs after the answer.
    - `update_stock_picking_pool(action, tickers)`: Replaces / adds / removes tickers of the manual selection (switching the tab to manual mode), or resets it to the default pool, **for the current session only** (tickers validated on Yahoo).
    - `screen_quality_stocks(universe, top_n, min_roic, min_earnings_growth, min_quality_score, min_operating_margin, min_net_margin, min_fcf_margin, max_net_debt_ebitda, apply_to_pool)`: Screens a universe — S&P 100 by default, Euro Stoxx 50 for "Europe", or one country (S&P 100 / Euro Stoxx 50 stocks listed there) — by quality criteria (earnings growth = annualised net income growth over the ~4 fiscal years Yahoo provides), ranked by Quality Score then ROIC; uses today's figures; `apply_to_pool=true` makes the result the manual selection (hindsight bias, e.g. "the 10 best stocks with ROIC > 15% and earnings growth > 12%/year").
    - `get_price_performance(ticker, period)`: Price move over a period (`1mo`…`10y`): return, high/low, max drawdown, worst/best days (dates to investigate), relative performance vs. a regional benchmark, regression-channel Z-score, distance to MA200 and RSI.
  - **Web Research via MCP:** The app acts as an **MCP client**. Servers are declared in `config/mcp_servers.json` (command, args, env, allowed tools, fixed arguments, result size cap); their tools are discovered at startup, converted to Ollama tool schemas (namespaced, e.g. `web_search`, `web_fetch_content`) and executed alongside the native tools. Default server: **DuckDuckGo** (`duckduckgo-mcp-server`, no API key) with `search` + `fetch_content`. Typical use case: *"Why has this stock been falling for 3 months?"* → `get_price_performance` → `get_ticker_news` → `web_search` / `web_fetch_content`, citing sources. Web search can be toggled off in the sidebar; only company names, tickers and topics leave the machine. If the MCP server cannot start, the agent keeps working with native tools only.
  - **Small-model friendliness:** Local models typically run on limited VRAM (4B-class models such as `qwen3.5:4b` / `phi4-mini`): keep the context window configurable (default 8K tokens), cap tool rounds per question, truncate tool outputs, and disable "thinking" mode when the model supports it.
  - **Images:** the chat input accepts images (paste, drop or attach; PNG/JPEG/WebP/GIF, up to 4, shrunk to 1568 px). They are sent only with their own question (OpenAI `image_url` data URLs on OpenRouter, `images` on Ollama) and replaced by a `[Attached image: name]` placeholder in later turns, so they do not fill the context window. If the chosen model cannot read images (OpenRouter `input_modalities`, Ollama `vision` capability), the question goes to `vision_model` (+ `vision_fallback_models`) in the cloud or to an installed vision model locally (`ollama.vision_models` order); in Auto mode the local fallback becomes a vision model too (or none). A notice names the model used; if no model can read images, the user is told how to get one.
  - **Graceful Fallback:** If the user selects a local Ollama model that does not support native tool calling (e.g., older models returning an API error on `tools`), automatically fall back to **context-injection mode** (injecting a compact Markdown summary of the active tab's data into the system prompt) and notify the user subtly.

### 7. Portfolio Tracker — second app (`portfolio_app.py`, `src/portfolio/`, `src/ui/portfolio/`)
Replaces the user's Google Sheets tracker for their real investments (built phase by phase). **Personal data stays local:** the SQLite database lives in the git-ignored `data/` folder and the spreadsheet exports (`*.xlsx`) are git-ignored too; the repository is public, so committed config holds no amounts, holdings, brokers or budget.
- **Sleeves:** each sleeve carries a target weight (editable, total never above 100%, validated in the UI and the database); its instruments — old lines kept without selling and new ones — all count towards it, and new purchases go to its active instrument (e.g. the MSCI World / EM IMI / World Small Cap lines live on in the "FTSE Global All Cap" sleeve, new money into `VGLA.DE`). Default sleeves in `config/portfolio_defaults.json`: FTSE Global All Cap 50%, Enhanced Brown Portfolio 20% (the United States strategy on a life-insurance contract, one instrument per Brown asset — Amundi S&P 500 Swap, Nasdaq-100 2x, a second gold ETC line `GLDA.DE`, iShares $ Treasury 7-10y, S&P World Energy, a "Euro fund (Brown)" line as cash; mapped in the `brown_sleeve` section), Stock Picking 5%, Cash (euro fund) 5%, SCPI 5%, Gold 5%, Momentum 5%, Bitcoin 4%, $MSTR 1%.
- **Parameters page:** sleeves & targets, active instrument per sleeve, monthly budget (income − expenses = monthly DCA), instruments (*market* pricing = justETF euro price by ISIN, Yahoo ticker as the fallback converted with `EUR<CCY>=X`, pence lines / 100; or *manual*), an *Add an asset* form (ISIN / ticker checked), latest-price check, editable accounts (envelope PEA / CTO / AV / savings), import of the former spreadsheets.
- **Transactions page:** log Buy / Sell / Dividend / Interest / Fee / Deposit / Withdrawal / Opening (positions held before the log; not a cash flow), amounts in euros (positive, the type gives the direction), filterable log editable in place (date, type, account, amount, quantity, comment; each row validated) with deletion, manual valuations (SCPI, euro fund, savings accounts).
- **Import:** the old transaction log becomes sleeve-level cash flows (labels mapped by `legacy_labels`; quantities not imported, one label often covered several successive instruments); the stock picking dashboard becomes Stock Picking instruments + opening positions in a "to assign" account.
- **Pages** (a horizontal radio, so only the open page fetches prices): Performance, Allocation & DCA, Stock Picking, Wealth, Backtest & Projections, Transactions, Parameters.
- **Positions** (`analytics.py`): instrument-level transactions — Opening / Buy add units and cost, Sell removes units and the matching share of the cost (average cost), a Fee with a quantity removes units; market value = units x today's euro price, manual lines = latest valuation + purchases − sales logged after it (a manual trade needs no quantity: the line then counts in euros, cost = net invested).
- **Performance:** per sleeve, money in (Buy, Deposit) and out (Sell, Dividend, Withdrawal; an arbitrage is a sale in one sleeve and a purchase in another; Opening is not a flow, Fee / Interest change the value only), gain = value + out − in, gain / money in, money-weighted annual return (XIRR, bisection); sold sleeves stay listed as "sold". Portfolio KPIs (value, net invested, gain, XIRR) over the in-portfolio sleeves (internal arbitrages cancel out); positions table with average cost, price source and date.
- **Allocation & DCA:** target vs actual weights as two donuts side by side (every sleeve shown, same colour per sleeve in both; 16-colour palette in `src/ui/portfolio/common.py`: the 8 validated slots + 8 darker steps ordered with the validator) + table (sleeves at 0% with nothing held are left out), then the month's DCA (budget amount, editable) with the spreadsheet's dynamic rule — shortfall_i = target_i x V − value_i, shown signed (negative = above target), only its positive part used; total shortfall < DCA → fill every shortfall + spread the rest by target weight (normalised if targets total < 100%), else pro rata to the shortfalls — next to the fixed split, the weight after, the active instrument to buy, its price, ≈ units and where it is held, plus a horizontal bar chart of the amount per line to buy (sleeve colours of the donuts); sleeves without an active instrument (Stock Picking) are split by hand. **Enhanced Brown detail** (`brown_sleeve.py`): the sleeve's amount is split between its ETFs with the same dynamic rule towards today's recommendation of the zone it follows (computed exactly as the Enhanced Brown tab does by default — same `brown_portfolio.json` tax, costs and winner criterion — so both apps show the same allocation; cached 1h) — an asset at 0% gets nothing and is not sold, an asset with no instrument has its weight renormalised away; one bar per ETF in the Brown colour and a detail table (weight today, actual, value, shortfall, DCA, price, ≈ units). **Next rebalancing** of the sleeve: the winner's next trade date (`BrownResult.next_trade`: calendar rules at their next month-end close, today if today is one; quadrant-change / target-move rules only once their trigger is met) and the arbitrages bringing every ETF to today's weight at today's prices (`rebalancing_trades`, optionally after this month's DCA; sales fund purchases, inside the contract so no tax), as diverging sell / buy bars + a table with ≈ units and the trading cost at the Brown cost rate. The snapshot also prices the active instruments and the Brown ETFs not held yet.
- **Wealth:** financial wealth, invested portfolio vs savings & current accounts, donut by asset class of the invested portfolio (savings and current accounts left out; fixed colour per class), table by account / envelope, detail by class x sleeve x account.
- **Stock Picking page:** the stocks held with the former dashboard's columns (company, ticker, ISIN, exchange, price €, shares, average cost, value, gain, performance — tinted red/green, full tint at ±50%) + weight and shares per account, a donut of each stock's weight (every stock shown, fixed colour per stock); comparison with the **S&P 500** (`SXR8.DE`) and the **MSCI World** (`EUNL.DE`), accumulating UCITS ETFs in euros (Yahoo histories): every euro put into the sleeve buys the index fund at that day's close (next close on non-trading days) and every euro taken out (sale, dividend paid out) sells it — same money, same dates; value, gain and money-weighted annual return side by side; two views: **Value (€)** (shadow index values, net invested, the sleeve's own curve with a triangle per day of purchases / sales, hover = the trades) and **Performance (growth of 100)** (time-weighted index — each day's growth = (value − money added that day) / previous value, so deposits, sales and dividends paid out are not performance — with the fall from the running peak in a second panel); a table of time-weighted return, max drawdown, distance to peak; **contribution of each stock** (value today + sales + dividends − purchases, sold stocks included, diverging bars best on top, detail table). The sleeve's own curve needs stock-level trades: the history since April 2026 is logged stock by stock from the broker statements.
- **Portfolio agent** (sidebar; `src/agent/portfolio_tools.py`, `src/ui/portfolio/agent.py`): same provider / model set-up as the main app (`src/ui/agent_chat.py`: Auto / OpenRouter / Ollama, memory, images; no web search). The user pastes or attaches a broker activity report / trade confirmation and asks to record it. Tools: `get_portfolio_reference` (today, transaction-type rules, account / sleeve / instrument names — **no balances or past amounts**) and `propose_transactions` (rows: date, kind, account, instrument by ISIN / ticker / name, sleeve, amount_eur, quantity, comment; exact or unique partial name matches; all-or-nothing validation with the database rules; dates not in the future; a missing instrument with a sleeve + ISIN / ticker becomes a *new instrument*; possible duplicates flagged). **The agent never writes:** a valid proposal goes to an approval card under the chat (table + warnings); only the user's **✅ Add** click writes it, atomically (`PortfolioDB.add_transactions`, source "agent"; new instruments created in the same transaction); **❌ Discard** drops it. Arbitrages (sales funding a purchase in the same account): sales recorded gross, all fees added to the purchase (counted once, in the new units' cost). One fund held for two sleeves (gold, euro fund) is resolved by the row's sleeve, else the agent asks. The prompt makes the model ask instead of guessing (account, euro amount of a foreign-currency trade, sleeve of a new instrument) and always show a recap table. **Advice:** with the sidebar switch *📊 Share my figures with the agent* (on by default) it also gets `get_portfolio_overview` (value, net invested, gain, XIRR, monthly DCA, value by envelope; per sleeve target / actual / value / gap € / active instrument / this month's dynamic DCA / accounts held in), `get_positions` (lines with envelope, units, average cost, value, unrealised gain) and `get_sleeve_performance` (computed by `src/portfolio/snapshot.py`, shared with the pages). For allocation / arbitrage questions the prompt orders: new money (dynamic DCA) first, then free arbitrages (inside one AV contract, inside the PEA), then taxable CTO sales with the 31.4% flat tax estimated; no move between envelopes, ask where an empty sleeve will live, ignore small gaps, never touch savings; suggestions only — a trade is recorded only once executed. Switch off: names only. In cloud mode a notice states that messages, pasted reports and tool results go to OpenRouter; Ollama keeps everything local. `portfolio_app.py` loads the dotenv file for `OPENROUTER_API_KEY`.
- **Price check:** the Parameters price panel compares each justETF price with the Yahoo close in euros and warns above a 10% gap (a wrong ISIN — e.g. Broadcom's former ISIN pointed to Visa).
- **Backtest & Projections page** (`dca_backtest.py`, `backtest` section of `config/portfolio_defaults.json`): monthly euro returns per sleeve from a proxy — FTSE Global All Cap = `VT` in euros, Enhanced Brown = the winner the Enhanced Brown tab recommends with its defaults (United States zone, tax 0, cost 0.1%, max Calmar), converted to euros with `EURUSD=X`, euro fund 3%/yr, SCPI 6%/yr (constant), Gold = `4GLD.DE`, Momentum = `XDEM.DE`, Bitcoin = `BTC-EUR` and $MSTR = `MSTR` in euros, both only from 2023-01-01 (targets re-normalised before); Stock Picking and sleeves without a proxy left out (targets re-normalised). Common start = first month of the last proxy (Oct 2014, XDEM). Every month the same amount (budget DCA, editable; optional initial capital) is invested at the start of the month, never sold: **fixed** = split by target weights, **dynamic** = the spreadsheet rule (`next_dca`, shortfalls on the value before the deposit). No tax / fee (same total bought). Shows value, money-weighted return, time-weighted max drawdown, the paths vs money invested, and a robustness table (both methods started every January with ≥ 3 years left). **Projection** from today's invested portfolio + the monthly DCA: 2,000 futures bootstrapped (i.i.d., fixed seed) from the winner's monthly time-weighted returns; p10 / median / p90 fan, optionally in today's euros (inflation input, default 2%), table at 5 / 10 / 20 / 30 years and the chosen horizon.

---

## Engineering & Performance Standards
1. **`uv`-First Workflow:**
   - Initialize and manage the project strictly via `uv`.
   - Add runtime dependencies with `uv add <pkg>` and development tools with `uv add --dev pytest ruff`.
   - Execute all scripts, tests, and linters via `uv run ...` so the locked virtual environment is used consistently.
2. **No blocking `time.sleep()` in UI threads:** Replace the notebook's `tqdm` + `time.sleep(10)` loop with `@st.cache_data(ttl=3600)`, bounded `ThreadPoolExecutor` concurrency (e.g., `max_workers=5` to respect Yahoo rate limits), retry with exponential backoff, and a clean `st.progress` indicator during cold fetches.
3. **Strict Data Hygiene:**
   - Always flatten `pd.MultiIndex` columns returned by `yf.download`.
   - Do not use bare `except: continue`. Catch specific exceptions, log them, and display a collapsible *"Skipped / Incomplete Tickers"* note if any ticker fails.
   - Format percentages, ratios, and `N/A` values cleanly in Streamlit (`st.dataframe` with `column_config` or Pandas `Styler`).
4. **Unit Tests:** Cover edge cases in `tests/` (negative oldest EPS in growth formulas, zero/negative invested capital in ROIC, missing EBITDA, regression channel Z-score math, and quadrant classification logic).

---

## Developer Commands
- Sync environment & lockfile: `uv sync`
- Add a dependency: `uv add <package>` (or `uv add --dev <package>`)
- Launch Streamlit app: `uv run streamlit run app.py`
- Launch the Portfolio Tracker: `uv run streamlit run portfolio_app.py`
- Run test suite: `uv run pytest`
- Lint & format: `uv run ruff check . && uv run ruff format .`
