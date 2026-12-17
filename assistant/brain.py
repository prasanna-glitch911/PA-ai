"""AI reasoning and tool-calling engine for the personal assistant."""

from __future__ import annotations

from datetime import datetime
import json
import os
from typing import Any, Callable, Iterator
import urllib.error
import urllib.request

from .actions import ActionRegistry
from .memory import MemoryStore


DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-4-hydrogen",
    "openai": "gpt-4o-mini",
    "ollama": "llama3.2",
}

GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-4-neon",
)

BASE_SYSTEM_PROMPT = (
    "You are a helpful, practical personal AI assistant running on the user's PC. "
    "You have persistent memory, notes/tasks, local workspace file tools, web_search, "
    "fetch_webpage_text, and Windows app/URL launchers. "
    "Use tools whenever factual accuracy, current date/time, saved notes, or local state is needed. "
    "For current events, current political officeholders, recent elections, live news, weather, prices, "
    "or anything that could have changed recently, ALWAYS call web_search first instead of answering from training memory. "
    "Never assume a tool is broken based on earlier messages—always retry the tool when fresh info is needed. "
    "Resolve follow-up questions (like 'full name', 'who is he', 'tell me more') from the recent conversation subject first; "
    "only check recall_memory or the user's saved profile when the user asks about themselves (e.g. 'my name', 'my preferences'). "
    "When the user shares personal preferences or facts worth remembering, store them with remember_fact. "
    "Keep answers concise, clear, and honest about what actions succeeded or failed."
)

ToolCallback = Callable[[str, dict[str, Any], dict[str, Any]], None]


class AssistantBrain:
    """Orchestrates LLM calls, memory context injection, and tool execution."""

    def __init__(
        self,
        memory: MemoryStore,
        actions: ActionRegistry,
        provider: str | None = None,
        model: str | None = None,
        max_tool_rounds: int = 8,
    ) -> None:
        self.memory = memory
        self.actions = actions
        self.max_tool_rounds = max_tool_rounds
        self._gemini_client: Any = None
        self._openai_client: Any = None

        chosen_provider = (provider or os.getenv("ASSISTANT_PROVIDER") or "gemini").strip().lower()
        self.provider = chosen_provider if chosen_provider in DEFAULT_MODELS else "gemini"
        self.model = model or self._resolve_default_model(self.provider)
        self.reasoning_enabled = (os.getenv("GEMINI_THINKING_LEVEL") or "").lower() in {"high", "xhigh"}

    def _resolve_default_model(self, provider: str) -> str:
        env_map = {
            "gemini": "GEMINI_MODEL",
            "openai": "OPENAI_MODEL",
            "ollama": "OLLAMA_MODEL",
        }
        env_name = env_map.get(provider, "")
        return os.getenv(env_name) or DEFAULT_MODELS[provider]

    def set_provider(self, provider: str, model: str | None = None) -> None:
        """Switch the active LLM backend ('gemini', 'ollama', or 'openai')."""
        normalized = provider.strip().lower()
        if normalized not in DEFAULT_MODELS:
            supported = ", ".join(DEFAULT_MODELS.keys())
            raise ValueError(f"Unsupported provider '{provider}'. Choose from: {supported}")
        self.provider = normalized
        self.model = model or self._resolve_default_model(normalized)

    def reset_conversation(self) -> None:
        """Clear saved conversation history and reset remote session state."""
        self.memory.clear_history()

    def _build_system_instruction(self) -> str:
        now = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M (%Z)")
        header = f"{BASE_SYSTEM_PROMPT}\n\nCurrent local date/time: {now}"
        context = self.memory.build_context_summary()
        if not context:
            return header
        return f"{header}\n\n{context}"

    def _get_gemini_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        if os.getenv("GEMINI_GOOGLE_SEARCH", "0").strip().lower() in {"1", "true", "yes"}:
            tools.append({"type": "google_search"})
        tools.extend(self.actions.gemini_tools())
        return tools

    def _build_recent_history_block(self, limit: int = 12) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        for item in self.memory.get_history(limit=limit):
            role = item.get("role")
            text = item.get("text", "")
            if role in {"user", "assistant"} and text:
                messages.append({"role": role, "content": text})
        return messages

    def respond(
        self,
        user_message: str,
        on_tool_call: ToolCallback | None = None,
    ) -> str:
        """Process one user turn, run any requested actions, and return the full reply."""
        cleaned = user_message.strip()
        if not cleaned:
            return ""

        if self.provider == "gemini":
            reply = self._respond_gemini(cleaned, on_tool_call=on_tool_call)
        elif self.provider == "openai":
            reply = self._respond_openai(cleaned, on_tool_call=on_tool_call)
        elif self.provider == "ollama":
            reply = self._respond_ollama(cleaned, on_tool_call=on_tool_call)
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

        self.memory.append_message("user", cleaned)
        self.memory.append_message("assistant", reply)
        return reply

    def stream_respond(self, user_message: str) -> Iterator[dict[str, Any]]:
        """Stream events ('text', 'action', 'done') for one user turn."""
        cleaned = user_message.strip()
        if not cleaned:
            yield {"type": "done", "text": "", "model": self.model}
            return

        if self.provider == "gemini":
            yield from self._stream_gemini_response(cleaned)
            return

        if self.provider == "ollama":
            yield from self._stream_ollama_response(cleaned)
            return

        if self.provider == "openai":
            yield from self._stream_openai_response(cleaned)
            return

        raise ValueError(f"Unsupported provider: {self.provider}")

    # ---- Gemini Interactions API ----

    def _get_gemini_client(self) -> Any:
        if self._gemini_client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise RuntimeError(
                    "The 'google-genai' package is not installed. Run: python -m pip install -r requirements.txt"
                ) from exc
            self._gemini_client = genai.Client(
                http_options={"timeout": 20_000, "retry_options": {"attempts": 1}}
            )
        return self._gemini_client

    def _build_gemini_kwargs(
        self,
        model_name: str,
        current_input: Any,
        system_instruction: str,
        tools: list[dict[str, Any]],
        previous_id: str | None,
        stream: bool = False,
    ) -> dict[str, Any]:
        explicit_thinking = os.getenv("GEMINI_THINKING_LEVEL")
        if self.reasoning_enabled:
            thinking_level = "high"
        else:
            thinking_level = explicit_thinking or ("low" if model_name.startswith("gemini-4-") else None)
        kwargs: dict[str, Any] = {
            "model": model_name,
            "input": current_input,
            "system_instruction": system_instruction,
            "tools": tools,
            "timeout": 20.0,
        }
        if stream:
            kwargs["stream"] = True
        if thinking_level:
            kwargs["generation_config"] = {"thinking_level": thinking_level}
        if previous_id:
            kwargs["previous_interaction_id"] = previous_id
        return kwargs

    @staticmethod
    def _parse_args(raw_args: Any) -> dict[str, Any]:
        if isinstance(raw_args, dict):
            return raw_args
        if isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed = json.loads(raw_args)
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}

    def _run_gemini_tool_calls(
        self,
        calls: list[tuple[str, str, dict[str, Any]]],
        on_tool_call: ToolCallback | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Execute pending Gemini function calls and return (action_events, function_results)."""
        action_events: list[dict[str, Any]] = []
        function_results: list[dict[str, Any]] = []
        for call_id, name, args in calls:
            result = self.actions.execute(name, args)
            if on_tool_call is not None:
                on_tool_call(name, args, result)
            action_events.append(
                {"type": "action", "name": name, "args": args, "result": result}
            )
            function_results.append(
                {
                    "type": "function_result",
                    "name": name,
                    "call_id": call_id,
                    "result": [{"type": "text", "text": json.dumps(result)}],
                }
            )
        return action_events, function_results

    def _run_gemini_loop(
        self,
        client: Any,
        model_name: str,
        initial_input: Any,
        previous_id: str | None,
        on_tool_call: ToolCallback | None,
    ) -> tuple[str, str | None]:
        tools = self._get_gemini_tools()
        system_instruction = self._build_system_instruction()
        current_input = initial_input
        current_prev_id = previous_id
        interaction = None

        for _ in range(self.max_tool_rounds):
            kwargs = self._build_gemini_kwargs(
                model_name=model_name,
                current_input=current_input,
                system_instruction=system_instruction,
                tools=tools,
                previous_id=current_prev_id,
                stream=False,
            )
            interaction = client.interactions.create(**kwargs)
            if getattr(interaction, "status", None) == "failed":
                err = getattr(interaction, "error", None) or "Interaction failed."
                raise RuntimeError(f"Gemini interaction failed: {err}")
            current_prev_id = getattr(interaction, "id", None)

            steps = getattr(interaction, "steps", None) or []
            if on_tool_call is not None:
                for step in steps:
                    if getattr(step, "type", None) == "google_search_call":
                        on_tool_call("google_search", self._parse_args(getattr(step, "arguments", None)), {"ok": True})

            calls = [
                (step.id, step.name, self._parse_args(getattr(step, "arguments", None)))
                for step in steps
                if getattr(step, "type", None) == "function_call"
            ]
            if not calls:
                text = getattr(interaction, "output_text", None) or ""
                return text.strip(), current_prev_id

            _, function_results = self._run_gemini_tool_calls(calls, on_tool_call=on_tool_call)
            current_input = function_results

        fallback_text = getattr(interaction, "output_text", None) if interaction else None
        return (
            (fallback_text or "Reached maximum tool-calling steps for this turn.").strip(),
            current_prev_id,
        )

    def _stream_gemini_loop(
        self,
        client: Any,
        model_name: str,
        initial_input: Any,
        previous_id: str | None,
        state: dict[str, Any],
    ) -> Iterator[dict[str, Any]]:
        tools = self._get_gemini_tools()
        system_instruction = self._build_system_instruction()
        current_input = initial_input
        current_prev_id = previous_id
        all_text: list[str] = []

        for _ in range(self.max_tool_rounds):
            kwargs = self._build_gemini_kwargs(
                model_name=model_name,
                current_input=current_input,
                system_instruction=system_instruction,
                tools=tools,
                previous_id=current_prev_id,
                stream=True,
            )
            stream = client.interactions.create(**kwargs)
            interaction_id: str | None = current_prev_id
            pending_calls: dict[int, dict[str, Any]] = {}
            completed_steps: list[Any] = []

            for event in stream:
                ev_type = getattr(event, "event_type", None)
                if ev_type == "interaction.created":
                    interaction_id = getattr(getattr(event, "interaction", None), "id", None) or interaction_id
                elif ev_type == "step.start":
                    step = getattr(event, "step", None)
                    idx = getattr(event, "index", 0)
                    s_type = getattr(step, "type", None)
                    if s_type == "google_search_call":
                        yield {
                            "type": "action",
                            "name": "google_search",
                            "args": self._parse_args(getattr(step, "arguments", None)),
                            "result": {"ok": True},
                        }
                    elif s_type == "function_call":
                        pending_calls[idx] = {
                            "id": step.id,
                            "name": step.name,
                            "arguments": getattr(step, "arguments", None),
                            "chunks": [],
                        }
                elif ev_type == "step.delta":
                    delta = getattr(event, "delta", None)
                    d_type = getattr(delta, "type", None)
                    if d_type == "text":
                        chunk = getattr(delta, "text", "") or ""
                        if chunk:
                            all_text.append(chunk)
                            state["emitted_text"] = True
                            yield {"type": "text", "text": chunk}
                    elif d_type == "arguments_delta":
                        idx = getattr(event, "index", 0)
                        if idx in pending_calls:
                            arg_delta = getattr(delta, "arguments", "")
                            if isinstance(arg_delta, dict):
                                pending_calls[idx]["arguments"] = arg_delta
                            elif isinstance(arg_delta, str):
                                pending_calls[idx]["chunks"].append(arg_delta)
                elif ev_type == "interaction.completed":
                    inter = getattr(event, "interaction", None)
                    interaction_id = getattr(inter, "id", None) or interaction_id
                    if getattr(inter, "status", None) == "failed":
                        err = getattr(inter, "error", None) or "Interaction failed."
                        raise RuntimeError(f"Gemini interaction failed: {err}")
                    completed_steps = getattr(inter, "steps", None) or []
                elif ev_type == "error":
                    err = getattr(event, "error", None) or "Streaming error."
                    raise RuntimeError(f"Gemini streaming error: {err}")

            current_prev_id = interaction_id

            calls: list[tuple[str, str, dict[str, Any]]] = []
            if pending_calls:
                for idx in sorted(pending_calls):
                    entry = pending_calls[idx]
                    chunk_text = "".join(entry["chunks"]).strip()
                    raw_args = chunk_text if chunk_text else entry["arguments"]
                    calls.append((entry["id"], entry["name"], self._parse_args(raw_args)))
            elif completed_steps:
                calls = [
                    (step.id, step.name, self._parse_args(getattr(step, "arguments", None)))
                    for step in completed_steps
                    if getattr(step, "type", None) == "function_call"
                ]

            if not calls:
                state["reply"] = "".join(all_text).strip()
                state["interaction_id"] = current_prev_id
                return

            action_events, function_results = self._run_gemini_tool_calls(calls)
            for ev in action_events:
                yield ev
            current_input = function_results

        state["reply"] = "".join(all_text).strip() or "Reached maximum tool-calling steps for this turn."
        state["interaction_id"] = current_prev_id

    @staticmethod
    def _is_transient_gemini_error(exc: Exception) -> bool:
        msg = str(exc).lower()
        name = type(exc).__name__.lower()
        return any(
            marker in msg or marker in name
            for marker in (
                "503",
                "429",
                "too_many_requests",
                "rate limit",
                "quota",
                "resource_exhausted",
                "service_unavailable",
                "high demand",
                "timed out",
                "timeout",
            )
        )

    def _build_replay_prompt(self, user_message: str) -> str:
        history = self._build_recent_history_block(limit=10)
        if not history:
            return user_message
        transcript = "\n".join(
            f"{msg['role'].capitalize()}: {msg['content']}" for msg in history
        )
        return (
            f"Recent conversation history:\n{transcript}\n\n"
            f"Current user message: {user_message}"
        )

    def _save_gemini_session(self, candidate_model: str, new_id: str | None) -> None:
        if new_id:
            self.memory.set_session_value("gemini_interaction_id", new_id)
            self.memory.set_session_value("gemini_interaction_model", candidate_model)
        else:
            self.memory.set_session_value("gemini_interaction_id", None)
            self.memory.set_session_value("gemini_interaction_model", None)

    def _resolve_gemini_turn_input(
        self,
        candidate_model: str,
        user_message: str,
        previous_id: str | None,
        previous_model: str | None,
    ) -> tuple[str, str | None]:
        if previous_id and previous_model == candidate_model:
            return user_message, previous_id
        return self._build_replay_prompt(user_message), None

    def _respond_gemini(
        self,
        user_message: str,
        on_tool_call: ToolCallback | None = None,
    ) -> str:
        client = self._get_gemini_client()
        previous_id = self.memory.get_session_value("gemini_interaction_id")
        previous_model = self.memory.get_session_value("gemini_interaction_model")
        candidates = [self.model, *(m for m in GEMINI_FALLBACK_MODELS if m != self.model)]

        last_exc: Exception | None = None
        for candidate_model in candidates:
            initial_input, use_prev_id = self._resolve_gemini_turn_input(
                candidate_model, user_message, previous_id, previous_model
            )
            try:
                reply, new_id = self._run_gemini_loop(
                    client=client,
                    model_name=candidate_model,
                    initial_input=initial_input,
                    previous_id=use_prev_id,
                    on_tool_call=on_tool_call,
                )
                self._save_gemini_session(candidate_model, new_id)
                return reply
            except Exception as exc:
                last_exc = exc
                if use_prev_id and not self._is_transient_gemini_error(exc):
                    try:
                        reply, new_id = self._run_gemini_loop(
                            client=client,
                            model_name=candidate_model,
                            initial_input=self._build_replay_prompt(user_message),
                            previous_id=None,
                            on_tool_call=on_tool_call,
                        )
                        self._save_gemini_session(candidate_model, new_id)
                        return reply
                    except Exception as retry_exc:
                        last_exc = retry_exc
                if not self._is_transient_gemini_error(last_exc):
                    raise last_exc

        assert last_exc is not None
        raise last_exc

    def _stream_gemini_response(self, user_message: str) -> Iterator[dict[str, Any]]:
        client = self._get_gemini_client()
        previous_id = self.memory.get_session_value("gemini_interaction_id")
        previous_model = self.memory.get_session_value("gemini_interaction_model")
        candidates = [self.model, *(m for m in GEMINI_FALLBACK_MODELS if m != self.model)]

        last_exc: Exception | None = None
        for candidate_model in candidates:
            initial_input, use_prev_id = self._resolve_gemini_turn_input(
                candidate_model, user_message, previous_id, previous_model
            )
            state: dict[str, Any] = {"emitted_text": False, "reply": "", "interaction_id": None}
            try:
                yield from self._stream_gemini_loop(
                    client=client,
                    model_name=candidate_model,
                    initial_input=initial_input,
                    previous_id=use_prev_id,
                    state=state,
                )
                reply = state["reply"]
                self._save_gemini_session(candidate_model, state["interaction_id"])
                self.memory.append_message("user", user_message)
                self.memory.append_message("assistant", reply)
                yield {"type": "done", "text": reply, "model": candidate_model}
                return
            except Exception as exc:
                last_exc = exc
                if state["emitted_text"]:
                    raise
                if use_prev_id and not self._is_transient_gemini_error(exc):
                    state = {"emitted_text": False, "reply": "", "interaction_id": None}
                    try:
                        yield from self._stream_gemini_loop(
                            client=client,
                            model_name=candidate_model,
                            initial_input=self._build_replay_prompt(user_message),
                            previous_id=None,
                            state=state,
                        )
                        reply = state["reply"]
                        self._save_gemini_session(candidate_model, state["interaction_id"])
                        self.memory.append_message("user", user_message)
                        self.memory.append_message("assistant", reply)
                        yield {"type": "done", "text": reply, "model": candidate_model}
                        return
                    except Exception as retry_exc:
                        last_exc = retry_exc
                        if state["emitted_text"]:
                            raise
                if not self._is_transient_gemini_error(last_exc):
                    raise last_exc

        assert last_exc is not None
        raise last_exc

    # ---- OpenAI Chat Completions ----

    def _get_openai_client(self) -> Any:
        if self._openai_client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "The 'openai' package is not installed. Run: python -m pip install openai"
                ) from exc
            self._openai_client = OpenAI()
        return self._openai_client

    def _respond_openai(
        self,
        user_message: str,
        on_tool_call: ToolCallback | None = None,
    ) -> str:
        client = self._get_openai_client()
        tools = self.actions.openai_tools()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_instruction()},
            *self._build_recent_history_block(limit=16),
            {"role": "user", "content": user_message},
        ]

        for _ in range(self.max_tool_rounds):
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
            )
            message = response.choices[0].message
            tool_calls = getattr(message, "tool_calls", None) or []

            if not tool_calls:
                return (message.content or "").strip()

            messages.append(message.model_dump(exclude_none=True))
            for call in tool_calls:
                parsed_args = self._parse_args(call.function.arguments)
                result = self.actions.execute(call.function.name, parsed_args)
                if on_tool_call is not None:
                    on_tool_call(call.function.name, parsed_args, result)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result),
                    }
                )

        return "Reached maximum tool-calling steps for this turn."

    def _stream_openai_response(self, user_message: str) -> Iterator[dict[str, Any]]:
        client = self._get_openai_client()
        tools = self.actions.openai_tools()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_instruction()},
            *self._build_recent_history_block(limit=16),
            {"role": "user", "content": user_message},
        ]
        all_text: list[str] = []

        for _ in range(self.max_tool_rounds):
            stream = client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                stream=True,
            )
            pending_calls: dict[int, dict[str, Any]] = {}
            round_text: list[str] = []

            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if getattr(delta, "content", None):
                    piece = delta.content
                    round_text.append(piece)
                    all_text.append(piece)
                    yield {"type": "text", "text": piece}
                for tc in getattr(delta, "tool_calls", None) or []:
                    idx = tc.index
                    entry = pending_calls.setdefault(
                        idx, {"id": tc.id or f"call_{idx}", "name": "", "args": []}
                    )
                    if tc.id:
                        entry["id"] = tc.id
                    if tc.function and tc.function.name:
                        entry["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        entry["args"].append(tc.function.arguments)

            if not pending_calls:
                reply = "".join(all_text).strip()
                self.memory.append_message("user", user_message)
                self.memory.append_message("assistant", reply)
                yield {"type": "done", "text": reply, "model": self.model}
                return

            ordered_calls = [pending_calls[idx] for idx in sorted(pending_calls)]
            messages.append(
                {
                    "role": "assistant",
                    "content": "".join(round_text) or None,
                    "tool_calls": [
                        {
                            "id": item["id"],
                            "type": "function",
                            "function": {"name": item["name"], "arguments": "".join(item["args"]) or "{}"},
                        }
                        for item in ordered_calls
                    ],
                }
            )
            for item in ordered_calls:
                parsed_args = self._parse_args("".join(item["args"]))
                result = self.actions.execute(item["name"], parsed_args)
                yield {"type": "action", "name": item["name"], "args": parsed_args, "result": result}
                messages.append(
                    {"role": "tool", "tool_call_id": item["id"], "content": json.dumps(result)}
                )

        reply = "".join(all_text).strip() or "Reached maximum tool-calling steps for this turn."
        self.memory.append_message("user", user_message)
        self.memory.append_message("assistant", reply)
        yield {"type": "done", "text": reply, "model": self.model}

    # ---- Local Ollama (/api/chat) ----

    def _ollama_chat_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        base_url = (os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {base_url}. Is Ollama running? ({exc})"
            ) from exc

    def _respond_ollama(
        self,
        user_message: str,
        on_tool_call: ToolCallback | None = None,
    ) -> str:
        tools = self.actions.openai_tools()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_instruction()},
            *self._build_recent_history_block(limit=16),
            {"role": "user", "content": user_message},
        ]

        for _ in range(self.max_tool_rounds):
            data = self._ollama_chat_request(
                {
                    "model": self.model,
                    "messages": messages,
                    "tools": tools,
                    "stream": False,
                }
            )
            message = data.get("message") or {}
            tool_calls = message.get("tool_calls") or []

            if not tool_calls:
                return str(message.get("content", "")).strip()

            messages.append(message)
            for call in tool_calls:
                fn = call.get("function") or {}
                fn_name = fn.get("name", "")
                fn_args = self._parse_args(fn.get("arguments"))
                result = self.actions.execute(fn_name, fn_args)
                if on_tool_call is not None:
                    on_tool_call(fn_name, fn_args, result)
                messages.append({"role": "tool", "content": json.dumps(result)})

        return "Reached maximum tool-calling steps for this turn."

    def _stream_ollama_response(self, user_message: str) -> Iterator[dict[str, Any]]:
        base_url = (os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        tools = self.actions.openai_tools()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_instruction()},
            *self._build_recent_history_block(limit=16),
            {"role": "user", "content": user_message},
        ]
        all_text: list[str] = []

        for _ in range(self.max_tool_rounds):
            body = json.dumps(
                {"model": self.model, "messages": messages, "tools": tools, "stream": True}
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/api/chat",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            round_text: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8").strip()
                        if not line:
                            continue
                        chunk = json.loads(line)
                        msg = chunk.get("message") or {}
                        piece = msg.get("content") or ""
                        if piece:
                            round_text.append(piece)
                            all_text.append(piece)
                            yield {"type": "text", "text": piece}
                        if msg.get("tool_calls"):
                            tool_calls.extend(msg["tool_calls"])
            except urllib.error.URLError as exc:
                raise RuntimeError(
                    f"Could not reach Ollama at {base_url}. Is Ollama running? ({exc})"
                ) from exc

            if not tool_calls:
                reply = "".join(all_text).strip()
                self.memory.append_message("user", user_message)
                self.memory.append_message("assistant", reply)
                yield {"type": "done", "text": reply, "model": self.model}
                return

            messages.append({"role": "assistant", "content": "".join(round_text), "tool_calls": tool_calls})
            for call in tool_calls:
                fn = call.get("function") or {}
                fn_name = fn.get("name", "")
                fn_args = self._parse_args(fn.get("arguments"))
                result = self.actions.execute(fn_name, fn_args)
                yield {"type": "action", "name": fn_name, "args": fn_args, "result": result}
                messages.append({"role": "tool", "content": json.dumps(result)})

        reply = "".join(all_text).strip() or "Reached maximum tool-calling steps for this turn."
        self.memory.append_message("user", user_message)
        self.memory.append_message("assistant", reply)
        yield {"type": "done", "text": reply, "model": self.model}
