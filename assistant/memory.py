"""Persistent local memory store for the personal assistant."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _derive_chat_title(text: str, max_len: int = 44) -> str:
    """Build a short single-line title from the first user message."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


class MemoryStore:
    """Manages persistent facts, notes/tasks, and saved chat threads in data/."""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.facts_path = self.data_dir / "memory.json"
        self.notes_path = self.data_dir / "notes.json"
        self.history_path = self.data_dir / "conversations.json"
        self.chats_path = self.data_dir / "chats.json"
        self.session_path = self.data_dir / "session.json"

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (json.JSONDecodeError, OSError):
            return default

    def _write_json(self, path: Path, payload: Any) -> None:
        tmp_path = path.with_suffix(f"{path.suffix}.tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
        tmp_path.replace(path)

    # ---- Long-term facts ----

    def remember_fact(self, key: str, value: str) -> dict[str, Any]:
        """Store or update a persistent fact or user preference."""
        normalized_key = key.strip().lower()
        if not normalized_key:
            raise ValueError("Fact key must not be empty.")
        facts = self._read_json(self.facts_path, {})
        entry = {"value": value.strip(), "updated_at": _utc_now_iso()}
        facts[normalized_key] = entry
        self._write_json(self.facts_path, facts)
        return {"key": normalized_key, **entry}

    def get_all_facts(self) -> dict[str, dict[str, Any]]:
        """Return all stored facts keyed by normalized name."""
        data = self._read_json(self.facts_path, {})
        return data if isinstance(data, dict) else {}

    def search_facts(self, query: str = "") -> dict[str, dict[str, Any]]:
        """Return facts matching query in key or value, or all facts if query is empty."""
        facts = self.get_all_facts()
        needle = query.strip().lower()
        if not needle:
            return facts
        return {
            k: v
            for k, v in facts.items()
            if needle in k or needle in str(v.get("value", "")).lower()
        }

    def forget_fact(self, key: str) -> bool:
        """Delete a stored fact by key. Returns True if it existed."""
        normalized_key = key.strip().lower()
        facts = self.get_all_facts()
        if normalized_key not in facts:
            return False
        del facts[normalized_key]
        self._write_json(self.facts_path, facts)
        return True

    # ---- Notes & tasks ----

    def _load_notes(self) -> list[dict[str, Any]]:
        data = self._read_json(self.notes_path, [])
        return data if isinstance(data, list) else []

    def add_note(
        self,
        title: str,
        content: str = "",
        kind: str = "note",
        due: str | None = None,
    ) -> dict[str, Any]:
        """Create a new note or task/reminder."""
        notes = self._load_notes()
        next_id = max((item.get("id", 0) for item in notes), default=0) + 1
        normalized_kind = kind if kind in {"note", "task"} else "note"
        entry = {
            "id": next_id,
            "title": title.strip(),
            "content": content.strip(),
            "kind": normalized_kind,
            "due": due.strip() if due else None,
            "done": False,
            "created_at": _utc_now_iso(),
        }
        notes.append(entry)
        self._write_json(self.notes_path, notes)
        return entry

    def list_notes(
        self,
        kind: str | None = None,
        include_done: bool = True,
    ) -> list[dict[str, Any]]:
        """List saved notes and tasks, optionally filtered by kind and status."""
        notes = self._load_notes()
        result: list[dict[str, Any]] = []
        for item in notes:
            if kind and item.get("kind") != kind:
                continue
            if not include_done and item.get("done"):
                continue
            result.append(item)
        return result

    def complete_note(self, note_id: int) -> dict[str, Any] | None:
        """Mark a note or task as done by ID."""
        notes = self._load_notes()
        for item in notes:
            if item.get("id") == note_id:
                item["done"] = True
                item["completed_at"] = _utc_now_iso()
                self._write_json(self.notes_path, notes)
                return item
        return None

    def delete_note(self, note_id: int) -> bool:
        """Remove a note or task by ID."""
        notes = self._load_notes()
        remaining = [item for item in notes if item.get("id") != note_id]
        if len(remaining) == len(notes):
            return False
        self._write_json(self.notes_path, remaining)
        return True

    # ---- Saved chat threads & conversation history ----

    def _load_chats_store(self) -> dict[str, Any]:
        if not self.chats_path.exists():
            legacy_history = self._read_json(self.history_path, [])
            if isinstance(legacy_history, list) and legacy_history:
                first_user = next(
                    (m.get("text", "") for m in legacy_history if m.get("role") == "user"),
                    "Previous Chat",
                )
                now = _utc_now_iso()
                chat_id = f"chat_{time.time_ns()}"
                store = {
                    "active_chat_id": chat_id,
                    "chats": [
                        {
                            "id": chat_id,
                            "title": _derive_chat_title(first_user),
                            "created_at": now,
                            "updated_at": now,
                            "interaction_id": self.get_session_value("gemini_interaction_id"),
                            "interaction_model": self.get_session_value("gemini_interaction_model"),
                            "messages": legacy_history,
                        }
                    ],
                }
                self._write_json(self.chats_path, store)
                return store
            return {"active_chat_id": None, "chats": []}

        data = self._read_json(self.chats_path, {"active_chat_id": None, "chats": []})
        if not isinstance(data, dict):
            return {"active_chat_id": None, "chats": []}
        chats = data.get("chats")
        if not isinstance(chats, list):
            chats = []
        return {"active_chat_id": data.get("active_chat_id"), "chats": chats}

    def _save_chats_store(self, store: dict[str, Any]) -> None:
        self._write_json(self.chats_path, store)

    def _find_chat(self, store: dict[str, Any], chat_id: str | None) -> dict[str, Any] | None:
        if not chat_id:
            return None
        for chat in store.get("chats", []):
            if chat.get("id") == chat_id:
                return chat
        return None

    def get_active_chat_id(self) -> str | None:
        """Return the currently active chat ID, or None if on a blank new chat."""
        return self._load_chats_store().get("active_chat_id")

    def list_chats(self) -> list[dict[str, Any]]:
        """Return saved chat thread summaries ordered most recent first."""
        store = self._load_chats_store()
        chats = sorted(
            store.get("chats", []),
            key=lambda c: (str(c.get("updated_at") or ""), str(c.get("id") or "")),
            reverse=True,
        )
        return [
            {
                "id": chat.get("id"),
                "title": chat.get("title") or "New Chat",
                "updated_at": chat.get("updated_at"),
                "message_count": len(chat.get("messages") or []),
            }
            for chat in chats
        ]

    def start_new_chat(self) -> None:
        """Start a fresh blank chat without deleting previously saved chats."""
        store = self._load_chats_store()
        store["active_chat_id"] = None
        self._save_chats_store(store)
        self._write_json(self.history_path, [])
        self._set_session_raw("gemini_interaction_id", None)
        self._set_session_raw("gemini_interaction_model", None)

    def select_chat(self, chat_id: str) -> dict[str, Any] | None:
        """Switch to a saved chat thread and restore its messages & session metadata."""
        store = self._load_chats_store()
        chat = self._find_chat(store, chat_id)
        if chat is None:
            return None
        store["active_chat_id"] = chat_id
        self._save_chats_store(store)
        messages = chat.get("messages") or []
        self._write_json(self.history_path, messages)
        self._set_session_raw("gemini_interaction_id", chat.get("interaction_id"))
        self._set_session_raw("gemini_interaction_model", chat.get("interaction_model"))
        return chat

    def delete_chat(self, chat_id: str) -> bool:
        """Delete a saved chat thread by ID."""
        store = self._load_chats_store()
        chats = store.get("chats", [])
        remaining = [c for c in chats if c.get("id") != chat_id]
        if len(remaining) == len(chats):
            return False
        store["chats"] = remaining
        was_active = store.get("active_chat_id") == chat_id
        if was_active:
            store["active_chat_id"] = None
        self._save_chats_store(store)
        if was_active:
            self._write_json(self.history_path, [])
            self._set_session_raw("gemini_interaction_id", None)
            self._set_session_raw("gemini_interaction_model", None)
        return True

    def append_message(self, role: str, text: str, max_messages: int = 200) -> None:
        """Append a message to the active chat thread (creating one if needed)."""
        store = self._load_chats_store()
        chat = self._find_chat(store, store.get("active_chat_id"))
        now = _utc_now_iso()

        if chat is None:
            chat_id = f"chat_{time.time_ns()}"
            title = _derive_chat_title(text) if role == "user" else "New Chat"
            chat = {
                "id": chat_id,
                "title": title,
                "created_at": now,
                "updated_at": now,
                "interaction_id": self.get_session_value("gemini_interaction_id"),
                "interaction_model": self.get_session_value("gemini_interaction_model"),
                "messages": [],
            }
            store["chats"].append(chat)
            store["active_chat_id"] = chat_id
        elif role == "user" and chat.get("title") in {None, "", "New Chat"}:
            chat["title"] = _derive_chat_title(text)

        messages = chat.setdefault("messages", [])
        messages.append({"role": role, "text": text, "timestamp": now})
        if len(messages) > max_messages:
            messages = messages[-max_messages:]
            chat["messages"] = messages
        chat["updated_at"] = now

        self._save_chats_store(store)
        self._write_json(self.history_path, messages)

    def get_history(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Return messages for the active chat thread."""
        store = self._load_chats_store()
        chat = self._find_chat(store, store.get("active_chat_id"))
        if chat is not None:
            data = chat.get("messages") or []
        else:
            data = self._read_json(self.history_path, [])
        if not isinstance(data, list):
            return []
        if limit is not None and limit > 0:
            return data[-limit:]
        return data

    def clear_history(self) -> None:
        """Start a fresh active chat while keeping saved threads in chats.json."""
        self.start_new_chat()

    def get_session_value(self, key: str, default: Any = None) -> Any:
        """Read a key from persisted session metadata."""
        session = self._read_json(self.session_path, {})
        if not isinstance(session, dict):
            return default
        return session.get(key, default)

    def _set_session_raw(self, key: str, value: Any) -> None:
        session = self._read_json(self.session_path, {})
        if not isinstance(session, dict):
            session = {}
        if value is None:
            session.pop(key, None)
        else:
            session[key] = value
        self._write_json(self.session_path, session)

    def set_session_value(self, key: str, value: Any) -> None:
        """Persist a key in session metadata and mirror interaction state to the active chat."""
        self._set_session_raw(key, value)
        if key in {"gemini_interaction_id", "gemini_interaction_model"}:
            store = self._load_chats_store()
            chat = self._find_chat(store, store.get("active_chat_id"))
            if chat is not None:
                field = "interaction_id" if key == "gemini_interaction_id" else "interaction_model"
                chat[field] = value
                self._save_chats_store(store)

    def build_context_summary(self) -> str:
        """Format stored facts and open tasks into a concise prompt context block."""
        sections: list[str] = []

        facts = self.get_all_facts()
        if facts:
            fact_lines = [f"- {k}: {v.get('value', '')}" for k, v in sorted(facts.items())]
            sections.append("Known user facts & preferences:\n" + "\n".join(fact_lines))

        open_tasks = self.list_notes(kind="task", include_done=False)
        if open_tasks:
            task_lines = []
            for task in open_tasks[:15]:
                due = f" (due: {task['due']})" if task.get("due") else ""
                task_lines.append(f"- [#{task['id']}] {task['title']}{due}")
            sections.append("Open tasks & reminders:\n" + "\n".join(task_lines))

        return "\n\n".join(sections)
