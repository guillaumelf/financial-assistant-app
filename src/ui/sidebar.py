"""Sidebar: universe selector, watchlist editor, cache control and the AI agent.

The agent panel is rendered *after* the tabs (see ``app.py``) so that it reads the freshly
computed screener tables and a long agent turn never delays the main views.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.agent import mcp_client
from src.agent.memory import ConversationMemory, fit_history, history_budget, ollama_summarizer
from src.agent.ollama_client import (
    DEFAULT_HOST,
    DEFAULT_MAX_TOOL_ROUNDS,
    DEFAULT_NUM_CTX,
    AgentError,
    AgentRunner,
    FallbackTarget,
    ModeFallback,
    ModelInfo,
    OllamaUnavailableError,
    ProviderSwitched,
    TextDelta,
    ToolCallFinished,
    ToolCallStarted,
    default_model_index,
    list_models,
    make_client,
)
from src.agent.openrouter_client import (
    CloudModel,
    OpenRouterChatClient,
    ProviderError,
    fetch_models,
    get_api_key,
    load_provider_config,
)
from src.agent.prompts import context_system_prompt, tool_system_prompt
from src.agent.tools import AgentContext, Toolbox
from src.agent.vision import (
    IMAGE_TOKENS,
    IMAGE_TYPES,
    MAX_IMAGES,
    MAX_UPLOAD_MB,
    Attachment,
    ImageError,
    attach_images,
    cloud_vision_model,
    local_vision_model,
    prepare_image,
)
from src.data import universes
from src.data.universes import Universe, UniverseName
from src.data.yf_client import TICKER_ERRORS, fetch_info
from src.ui import tab_picking
from src.ui.common import (
    STATE_MACRO_SUMMARY,
    STATE_OPPORTUNITY_TABLE,
    STATE_QUALITY_TABLE,
    STATE_RISK_FREE_PCT,
    STATE_UNIVERSE,
    STATE_WATCHLIST_OVERRIDE,
)

STATE_AGENT_MESSAGES = "agent_messages"
STATE_AGENT_MEMORY = "agent_memory"  # ConversationMemory (running summary of old messages)
SUGGESTED_MODEL = "qwen3.5:4b"
CHAT_HEIGHTS_PX = (300, 400, 500, 650)
DEFAULT_CHAT_HEIGHT_PX = 400
STATE_UNIVERSE_CHOICE = "universe_choice"
STATE_SWITCH_TO_PERSONAL = "switch_to_personal"  # set after an agent watchlist change
BASKET_HELP = (
    "**Personal Watchlist** can also be changed by the AI agent for this session only, e.g. "
    '*"screen NVDA, ASML.AS and MC.PA"* or *"add Novo Nordisk to my watchlist"*. '
    "Session changes are not saved unless you click **Save** under the basket."
)


def _add_tickers(raw: str, current: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Validate comma/space-separated tickers against Yahoo and add them. Returns errors."""
    updated = dict(current)
    errors: list[str] = []
    for token in raw.replace(",", " ").split():
        try:
            ticker = universes.normalize_ticker(token)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if ticker in updated:
            continue
        try:
            info = fetch_info(ticker)
        except TICKER_ERRORS as exc:
            errors.append(f"{ticker}: not found on Yahoo Finance ({type(exc).__name__})")
            continue
        updated[ticker] = str(info.get("shortName") or info.get("longName") or ticker)
    return updated, errors


def _render_watchlist_editor(tickers: dict[str, str], source: str) -> None:
    with st.expander(f"Edit watchlist ({len(tickers)} tickers)", expanded=False):
        with st.form("add_tickers", clear_on_submit=True, border=False):
            raw = st.text_input(
                "Add tickers",
                placeholder="e.g. NVO, MC.PA, 7203.T",
                help="Yahoo Finance symbols, separated by commas or spaces.",
            )
            if st.form_submit_button("Add", width="stretch") and raw.strip():
                with st.spinner("Checking tickers on Yahoo Finance..."):
                    updated, errors = _add_tickers(raw, tickers)
                for err in errors:
                    st.error(err)
                if updated != tickers:
                    universes.save_personal_watchlist(updated)
                    st.rerun()

        to_remove = st.multiselect(
            "Remove tickers",
            options=list(tickers),
            format_func=lambda t: f"{t} — {tickers[t]}",
        )
        col_remove, col_reset = st.columns(2)
        if col_remove.button("Remove", disabled=not to_remove, width="stretch"):
            universes.save_personal_watchlist(
                {t: n for t, n in tickers.items() if t not in to_remove}
            )
            st.rerun()
        if col_reset.button(
            "Reset to default",
            disabled=source == "default",
            width="stretch",
            help="Restore the notebook's default watchlist.",
        ):
            universes.reset_personal_watchlist()
            st.rerun()
        if source == "user":
            st.caption("Custom watchlist saved in `config/user_watchlist.json`.")


def _render_session_override(override: dict[str, str]) -> None:
    st.info(
        f"🤖 Session watchlist set by the AI agent ({len(override)} tickers). Not saved.",
        icon=None,
    )
    with st.expander("Session tickers", expanded=False):
        st.caption(" · ".join(f"{t} ({n})" for t, n in override.items()))
    col_restore, col_save = st.columns(2)
    if col_restore.button("↩️ Restore", width="stretch", help="Back to the saved watchlist."):
        st.session_state.pop(STATE_WATCHLIST_OVERRIDE, None)
        st.rerun()
    if col_save.button("💾 Save", width="stretch", help="Make it your saved watchlist."):
        universes.save_personal_watchlist(override)
        st.session_state.pop(STATE_WATCHLIST_OVERRIDE, None)
        st.rerun()


def render_sidebar() -> Universe:
    """Draw the sidebar and return the selected universe."""
    if st.session_state.pop(STATE_SWITCH_TO_PERSONAL, False):
        st.session_state[STATE_UNIVERSE_CHOICE] = UniverseName.PERSONAL.value
    override: dict[str, str] | None = st.session_state.get(STATE_WATCHLIST_OVERRIDE)
    with st.sidebar:
        st.header("Universe")
        choice = st.radio(
            "Stock basket",
            options=[u.value for u in UniverseName],
            key=STATE_UNIVERSE_CHOICE,
            help=BASKET_HELP,
        )
        is_personal = UniverseName(choice) is UniverseName.PERSONAL
        if is_personal and override:
            universe = Universe(UniverseName.PERSONAL.value, dict(override), "session")
        else:
            with st.spinner("Loading constituents..."):
                universe = universes.get_universe(choice)

        if universe.warning:
            st.warning(universe.warning, icon="⚠️")
        else:
            source_label = {
                "live": "live from Wikipedia",
                "user": "custom",
                "default": "default",
                "session": "session (AI agent)",
            }.get(universe.source, universe.source)
            st.caption(f"{len(universe.tickers)} tickers · {source_label}")

        if is_personal and override:
            _render_session_override(override)
        elif is_personal:
            _render_watchlist_editor(universe.tickers, universe.source)

        st.divider()
        if st.button(
            "🔄 Refresh market data",
            width="stretch",
            help="Clear cached Yahoo Finance data (1h TTL) and reload.",
        ):
            st.cache_data.clear()
            st.rerun()

    st.session_state[STATE_UNIVERSE] = universe
    return universe


# ---------------------------------------------------------------------------
# AI agent panel (OpenRouter by default, local Ollama fallback)
# ---------------------------------------------------------------------------

PROVIDER_AUTO = "Auto"
PROVIDER_CLOUD = "OpenRouter"
PROVIDER_LOCAL = "Ollama"
PROVIDERS = (PROVIDER_AUTO, PROVIDER_CLOUD, PROVIDER_LOCAL)
PROVIDER_HELP = (
    "**Auto**: OpenRouter (fast cloud model) and, if its credits/free quota are exhausted, "
    "the key is rejected or it is unreachable, your local Ollama model. "
    "**OpenRouter** / **Ollama**: use only that provider. With OpenRouter, questions, "
    "screener data and tool results are sent to OpenRouter and the model provider."
)


@st.cache_data(ttl=30, show_spinner=False)
def _ollama_models(host: str) -> list[ModelInfo]:
    return list_models(make_client(host))


@st.cache_data(ttl=3600, show_spinner=False)
def _cloud_models(free_only: bool) -> list[CloudModel]:
    return fetch_models(free_only)


@st.cache_resource(ttl=3600, show_spinner="Starting MCP servers...")
def _mcp_toolbox() -> mcp_client.McpToolbox:
    return mcp_client.discover_toolbox()


def _agent_context() -> AgentContext:
    universe = st.session_state.get(STATE_UNIVERSE)
    personal = st.session_state.get(STATE_WATCHLIST_OVERRIDE)
    if not personal:
        personal, _ = universes.load_personal_watchlist()
    return AgentContext(
        quality_table=st.session_state.get(STATE_QUALITY_TABLE),
        opportunity_table=st.session_state.get(STATE_OPPORTUNITY_TABLE),
        macro_summary=st.session_state.get(STATE_MACRO_SUMMARY),
        universe_name=universe.name if universe else "",
        risk_free_rate=float(st.session_state.get(STATE_RISK_FREE_PCT, 4.0)) / 100,
        personal_watchlist=dict(personal),
        picking_settings=tab_picking.current_settings(),
        picking_results=st.session_state.get(tab_picking.RESULTS_KEY),
    )


def _render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        if message.get("provider"):
            st.caption(message["provider"])
        if message.get("tools"):
            st.caption("🔧 " + " · ".join(message["tools"]))
        if message.get("notice"):
            st.caption(message["notice"])
        attachments: list[Attachment] = message.get("attachments") or []
        if attachments:
            st.image(
                [a.data for a in attachments], caption=[a.name for a in attachments], width=220
            )
        if message["content"] or not attachments:
            st.markdown(message["content"] or "_(no answer)_")


def _format_call(name: str, args: dict[str, Any]) -> str:
    rendered = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return f"`{name}({rendered})`"


def _served_label(runner: AgentRunner) -> str:
    label = runner.label
    if runner.served_by and runner.served_by != runner.model:
        label += f" (served by {runner.served_by})"  # OpenRouter-side model fallback
    return label


def _run_turn(runner: AgentRunner, history: list[dict[str, str]]) -> dict[str, Any]:
    """Stream one agent answer into an assistant chat bubble and return the stored message."""
    text, tools_used, notices = "", [], []
    with st.chat_message("assistant"):
        status_slot = st.container()
        placeholder = st.empty()
        placeholder.markdown("_Thinking..._")
        status = None
        for event in runner.run(history):
            match event:
                case TextDelta(text=delta):
                    text += delta
                    placeholder.markdown(text + " ▌")
                case ToolCallStarted(name=name, arguments=args):
                    if status is None:
                        status = status_slot.status("Using tools...", expanded=False)
                    status.update(label=f"🔧 {name}...")
                    status.markdown(_format_call(name, args))
                    tools_used.append(name)
                    if text and not text.endswith("\n"):
                        text += "\n\n"
                case ToolCallFinished(name=name, ok=ok, preview=preview):
                    if status is not None:
                        status.caption(("✅ " if ok else "⚠️ ") + preview[:160])
                case ProviderSwitched(reason=reason, target=target):
                    notices.append(f"⚠️ {reason}: switched to {target}.")
                    status_slot.caption(notices[-1])
                case ModeFallback(reason=reason):
                    notices.append(f"ℹ️ {reason}: answered from the screener data only.")
                    status_slot.caption(notices[-1])
                case AgentError(message=message):
                    st.error(message, icon="🚨")
        if status is not None:
            status.update(label=f"Used {len(tools_used)} tool call(s)", state="complete")
        placeholder.markdown(text or "_(no answer)_")
    return {
        "role": "assistant",
        "content": text,
        "tools": tools_used,
        "notice": " ".join(notices) or None,
        "provider": _served_label(runner),
    }


def _agent_settings(config: dict[str, Any]) -> tuple[int, int, bool]:
    with st.expander("Agent settings"):
        max_rounds = st.slider(
            "Max tool rounds per question",
            min_value=1,
            max_value=8,
            value=DEFAULT_MAX_TOOL_ROUNDS,
            key="agent_max_rounds",
        )
        st.toggle(
            "OpenRouter: free models only",
            value=bool(config["openrouter"].get("free_only", True)),
            key="agent_free_only",
        )
        num_ctx = st.select_slider(
            "Ollama context window (tokens)",
            options=[4096, 8192, 16384, 32768],
            value=DEFAULT_NUM_CTX,
            key="agent_num_ctx",
            help="Larger windows use more (V)RAM and are slower on small GPUs.",
        )
        summarize_local = st.toggle(
            "Ollama: summarize old messages",
            value=bool(config.get("ollama", {}).get("summarize_history", False)),
            key="agent_summarize_local",
            help="Off: the oldest messages are dropped when the context is full (fast). "
            "On: the local model condenses them (can take minutes on small GPUs).",
        )
        st.select_slider(
            "Chat height (px)",
            options=CHAT_HEIGHTS_PX,
            value=DEFAULT_CHAT_HEIGHT_PX,
            key="agent_chat_height",
            help="The conversation scrolls inside this box; the rest of the sidebar stays put.",
        )
        if st.button("Restart MCP servers", width="stretch"):
            _mcp_toolbox.clear()
    return int(num_ctx), int(max_rounds), bool(summarize_local)


def _select_cloud_model(config: dict[str, Any]) -> tuple[str, int, dict[str, bool]]:
    """Cloud model picker: live tool-capable list, config default first.
    Returns (id, context length, model id -> accepts images)."""
    free_only = bool(st.session_state.get("agent_free_only", config["openrouter"]["free_only"]))
    try:
        models = _cloud_models(free_only)
    except ProviderError:
        models = []
    by_id = {m.id: m for m in models}
    default = config["openrouter"]["default_model"]
    options = list(dict.fromkeys([default, *by_id]))
    choice = st.selectbox(
        "Cloud model (OpenRouter)",
        options=options,
        index=0,
        key="agent_cloud_model",
        format_func=lambda i: by_id[i].label if i in by_id else i,
        help="Tool-capable models, newest first. Default: the strongest free model.",
    )
    model = by_id.get(choice)
    images = {m.id: m.supports_images for m in models}
    return choice, model.context_length if model else 0, images


def _select_local_model(models: list[ModelInfo], label: str) -> ModelInfo:
    by_name = {m.name: m for m in models}
    name = st.selectbox(
        label,
        options=list(by_name),
        index=default_model_index(models),
        format_func=lambda n: by_name[n].label,
        key="agent_model",
    )
    return by_name[name]


def _local_models() -> list[ModelInfo] | None:
    """Installed Ollama models, or ``None`` when Ollama is offline."""
    try:
        return _ollama_models(DEFAULT_HOST)
    except OllamaUnavailableError:
        return None


def _ollama_offline_hint(models: list[ModelInfo] | None) -> None:
    if models is None:
        st.error("Ollama is offline", icon="🔌")
        st.caption(f"Start it with `ollama serve`, then `ollama pull {SUGGESTED_MODEL}`.")
        if st.button("Retry connection", width="stretch"):
            _ollama_models.clear()
            st.rerun()
    else:
        st.warning(f"No local chat model. Install one: `ollama pull {SUGGESTED_MODEL}`")


def render_agent_panel() -> None:
    """Provider/model pickers, web-search toggle and the chat (rendered at the end of the run)."""
    with st.sidebar:
        st.divider()
        st.header("🤖 AI Agent")
        config = load_provider_config()
        api_key = get_api_key(config)
        provider = st.radio(
            "Provider",
            PROVIDERS,
            horizontal=True,
            key="agent_provider",
            help=PROVIDER_HELP,
        )
        use_cloud = provider != PROVIDER_LOCAL and bool(api_key)
        if provider != PROVIDER_LOCAL and not api_key:
            st.caption(
                "🔑 No `OPENROUTER_API_KEY` found (environment, `.env` or Streamlit secrets)"
                + (": using local Ollama." if provider == PROVIDER_AUTO else ".")
            )
            if provider == PROVIDER_CLOUD:
                return

        cloud_id, cloud_ctx, cloud_images = (
            _select_cloud_model(config) if use_cloud else ("", 0, {})
        )
        local_models = _local_models() if provider != PROVIDER_CLOUD else []
        local: ModelInfo | None = None
        if local_models:
            label = "Local fallback model (Ollama)" if use_cloud else "Local model (Ollama)"
            local = _select_local_model(local_models, label)
        elif not use_cloud:
            _ollama_offline_hint(local_models)
            return
        elif provider == PROVIDER_AUTO:
            st.caption("💻 Local fallback unavailable (Ollama offline or no model).")

        primary_tools = use_cloud or (local is not None and local.supports_tools)
        web = st.toggle(
            "🌐 Web search (DuckDuckGo)",
            value=True,
            key="agent_web",
            disabled=not primary_tools,
            help="Lets the agent search the web and read pages through the MCP server. "
            "Only queries (company names, tickers, topics) are sent to the search engine.",
        )
        num_ctx, max_rounds, summarize_local = _agent_settings(config)

        mcp = _mcp_toolbox() if web and primary_tools else None
        if not primary_tools:
            st.caption("ℹ️ No tool support: context-injection mode (screener data only).")
        elif mcp is not None and mcp.errors:
            st.caption("⚠️ Web search unavailable: " + "; ".join(mcp.errors.values()))
        else:
            st.caption(
                "🛠️ Tools: screeners, ticker analysis, macro, news, performance, watchlist"
                + (", web search" if mcp is not None and mcp.tools else "")
            )

        messages: list[dict[str, Any]] = st.session_state.setdefault(STATE_AGENT_MESSAGES, [])
        # Fixed-height, self-scrolling chat box: the sidebar keeps a constant height, so the
        # Universe section stays visible however long the conversation gets.
        chat = st.container(
            height=int(st.session_state.get("agent_chat_height", DEFAULT_CHAT_HEIGHT_PX)),
            border=True,
            autoscroll=True,
        )
        with chat:
            if not messages:
                st.caption(
                    "💬 Ask e.g. *Why has ASML fallen over 3 months?* · *Analyse MSFT* · "
                    "*Best quality stocks at a fair price?*  \n📎 Paste, drop or attach an "
                    "image (chart, screenshot, statement) for the model to read it"
                    + (" — images are sent to OpenRouter." if use_cloud else ".")
                )
            for message in messages:
                _render_message(message)
        submitted = st.chat_input(
            "Ask about a stock, the screeners or the macro...",
            key="agent_input",
            accept_file="multiple",
            file_type=list(IMAGE_TYPES),
            max_upload_size=MAX_UPLOAD_MB,
        )
        memory: ConversationMemory = st.session_state.get(STATE_AGENT_MEMORY, ConversationMemory())
        if memory.summary:
            st.caption(
                f"🧠 {memory.summarized_upto} earlier messages condensed into a summary",
                help=memory.summary,
            )
        if messages and st.button("🗑️ Clear chat", width="stretch"):
            messages.clear()
            st.session_state.pop(STATE_AGENT_MEMORY, None)
            st.rerun()
        prompt, images = _read_submission(submitted)
        if not prompt and not images:
            return
        if images and not prompt:
            prompt = "Describe and analyse this image."
        user_message: dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            user_message["attachments"] = images
        messages.append(user_message)
        ctx = _agent_context()
        toolbox = Toolbox(context=ctx, mcp=mcp if mcp is not None and mcp.tools else None)
        local_client = make_client(DEFAULT_HOST)
        fallback = None
        if use_cloud:
            assert api_key is not None
            client: Any = OpenRouterChatClient(api_key, config)
            model_name, label, use_tools, thinking = (
                cloud_id,
                f"☁️ OpenRouter · {cloud_id}",
                True,
                False,
            )
            max_cloud_ctx = int(config["openrouter"].get("max_context_tokens", 32768))
            ctx_tokens = min(cloud_ctx or max_cloud_ctx, max_cloud_ctx)
            summarizer = ollama_summarizer(client, cloud_id, ctx_tokens)
            if provider == PROVIDER_AUTO and local is not None:
                fallback = FallbackTarget(
                    client=local_client,
                    model=local.name,
                    label=f"💻 Ollama · {local.name}",
                    use_tools=local.supports_tools,
                    supports_thinking=local.supports_thinking,
                    num_ctx=num_ctx,
                )
        else:
            assert local is not None
            client = local_client
            model_name, label = local.name, f"💻 Ollama · {local.name}"
            use_tools, thinking, ctx_tokens = local.supports_tools, local.supports_thinking, num_ctx
            summarizer = (
                ollama_summarizer(client, local.name, num_ctx, local.supports_thinking)
                if summarize_local
                else None
            )
        runner = AgentRunner(
            client=client,
            model=model_name,
            tool_prompt=tool_system_prompt(ctx, toolbox.has_web),
            context_prompt_factory=lambda: context_system_prompt(ctx),
            tools=toolbox.ollama_tools(),
            execute=toolbox.execute,
            use_tools=use_tools,
            supports_thinking=thinking,
            num_ctx=num_ctx,
            max_tool_rounds=max_rounds,
            label=label,
            fallback=fallback,
        )
        vision_notice = ""
        if images:
            routed = _route_images(runner, config, api_key, cloud_images, local, local_models)
            if routed is None:
                with chat:
                    _render_message(messages[-1])
                    reply = {"role": "assistant", "content": NO_VISION_MESSAGE, "tools": []}
                    _render_message(reply)
                messages.append(reply)
                return
            vision_notice = routed
            use_tools, ctx_tokens = runner.use_tools, (ctx_tokens if use_cloud else runner.num_ctx)
        system = runner.tool_prompt if use_tools else runner.context_prompt_factory()
        budget = history_budget(ctx_tokens, system, runner.tools if use_tools else [])
        budget = max(budget - IMAGE_TOKENS * len(images), 0)
        with chat:
            _render_message(messages[-1])
            with st.spinner("Condensing earlier conversation..."):
                history, memory = fit_history(messages, memory, budget, summarizer)
            st.session_state[STATE_AGENT_MEMORY] = memory
            attach_images(history, images)
            reply = _run_turn(runner, history)
        if vision_notice:
            reply["notice"] = f"{vision_notice} {reply['notice'] or ''}".strip()
        if ctx.watchlist_changed:
            _apply_watchlist_change(ctx.watchlist_override, reply)
        if ctx.picking_changed:
            _apply_picking_change(ctx.picking_override, reply)
        messages.append(reply)
        if ctx.watchlist_changed or ctx.picking_changed:
            st.rerun()  # reload the screeners / re-run the stock picking simulation


def _apply_watchlist_change(override: dict[str, str] | None, reply: dict[str, Any]) -> None:
    if override is None:
        st.session_state.pop(STATE_WATCHLIST_OVERRIDE, None)
        reply["notice"] = "🔄 Saved personal watchlist restored."
    else:
        st.session_state[STATE_WATCHLIST_OVERRIDE] = override
        reply["notice"] = f"🔄 Session watchlist updated ({len(override)} tickers)."
    st.session_state[STATE_SWITCH_TO_PERSONAL] = True


def _apply_picking_change(override: Any, reply: dict[str, Any]) -> None:
    tab_picking.request_settings_change(override)
    notice = (
        "🔄 Stock picking strategy reset to the default."
        if override is None
        else "🔄 Stock picking strategy updated: see the 💎 tab."
    )
    reply["notice"] = f"{reply['notice']} {notice}" if reply.get("notice") else notice


NO_VISION_MESSAGE = (
    "🖼️ None of the available models can read images. Pick an OpenRouter model marked 🖼️, "
    "set `vision_model` in `config/llm_providers.json`, or install a local vision model "
    "(e.g. `ollama pull qwen3.5:4b`)."
)


def _read_submission(submitted: Any) -> tuple[str, list[Attachment]]:
    """Text and prepared images of a ``st.chat_input`` submission (str or ChatInputValue)."""
    if submitted is None:
        return "", []
    if isinstance(submitted, str):
        return submitted.strip(), []
    files = list(submitted.files or [])
    if len(files) > MAX_IMAGES:
        st.warning(f"Only the first {MAX_IMAGES} images are sent.", icon="🖼️")
    images: list[Attachment] = []
    for file in files[:MAX_IMAGES]:
        try:
            images.append(prepare_image(file.name, file.getvalue()))
        except ImageError as exc:
            st.warning(str(exc), icon="🖼️")
    return (submitted.text or "").strip(), images


def _route_images(
    runner: AgentRunner,
    config: dict[str, Any],
    api_key: str | None,
    cloud_images: dict[str, bool],
    local: ModelInfo | None,
    local_models: list[ModelInfo] | None,
) -> str | None:
    """Point ``runner`` (and its local fallback) at models that can read images.
    Returns a notice ("" if the chosen models already can), or ``None`` if none can."""
    by_name = {m.name: m for m in local_models or []}
    local_choice = local_vision_model(
        local.name if local else "",
        {name: m.capabilities for name, m in by_name.items()},
        config.get("ollama", {}).get("vision_models", ()),
    )
    local_target = by_name.get(local_choice.model)
    notices: list[str] = []
    if isinstance(runner.client, OpenRouterChatClient):
        cloud_cfg = config["openrouter"]
        choice = cloud_vision_model(runner.model, cloud_images, cloud_cfg)
        if not choice.model:
            return None
        assert api_key is not None
        runner.client = OpenRouterChatClient(
            api_key, config, fallback_models=cloud_cfg.get("vision_fallback_models", [])
        )
        if choice.switched:
            notices.append(f"🖼️ {runner.model} cannot read images: sent to {choice.model}.")
            runner.model, runner.label = choice.model, f"☁️ OpenRouter · {choice.model}"
        fb = runner.fallback
        if fb is not None:
            runner.fallback = (
                None
                if local_target is None
                else FallbackTarget(
                    client=fb.client,
                    model=local_target.name,
                    label=f"💻 Ollama · {local_target.name}",
                    use_tools=local_target.supports_tools,
                    supports_thinking=local_target.supports_thinking,
                    num_ctx=fb.num_ctx,
                )
            )
        return " ".join(notices)
    if local_target is None:
        return None
    if local_choice.switched:
        notices.append(f"🖼️ {runner.model} cannot read images: sent to {local_target.name}.")
        runner.model, runner.label = local_target.name, f"💻 Ollama · {local_target.name}"
        runner.use_tools = local_target.supports_tools
        runner.supports_thinking = local_target.supports_thinking
    return " ".join(notices)
