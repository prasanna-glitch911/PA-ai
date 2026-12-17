"""Tool definitions and action handlers for the personal assistant."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import html
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import platform
import re
import shutil
import ssl
import subprocess
import sys
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
import xml.etree.ElementTree as ET

from .memory import MemoryStore


class _TextExtractor(HTMLParser):
    """Extracts visible text from HTML while ignoring script and style blocks."""

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "noscript"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "noscript"} and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            stripped = data.strip()
            if stripped:
                self._parts.append(stripped)

    def get_text(self) -> str:
        return " ".join(self._parts)


@dataclass(frozen=True)
class ToolSpec:
    """Describes a callable assistant action and its JSON Schema."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., dict[str, Any]]

    def to_gemini_tool(self) -> dict[str, Any]:
        """Serialize to Gemini Interactions API function tool format."""
        return {
            "type": "function",
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

    def to_openai_tool(self) -> dict[str, Any]:
        """Serialize to OpenAI / Ollama chat completions tool format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


_WINDOWS_APP_MAP: dict[str, str] = {
    "notepad": "notepad.exe",
    "calculator": "calc.exe",
    "calc": "calc.exe",
    "explorer": "explorer.exe",
    "paint": "mspaint.exe",
    "cmd": "cmd.exe",
    "powershell": "powershell.exe",
    "terminal": "wt.exe",
    "vscode": "code",
    "code": "code",
    "edge": "msedge.exe",
    "chrome": "chrome.exe",
    "settings": "ms-settings:",
}


class ActionRegistry:
    """Registers and executes assistant tools backed by MemoryStore and local OS."""

    def __init__(
        self,
        memory: MemoryStore,
        workspace_dir: Path | str | None = None,
    ) -> None:
        self.memory = memory
        self.workspace_dir = (
            Path(workspace_dir).resolve()
            if workspace_dir is not None
            else Path(__file__).resolve().parent.parent
        )
        self._tools: dict[str, ToolSpec] = {}
        self._register_builtin_tools()

    def register(self, spec: ToolSpec) -> None:
        """Add or replace a tool in the registry."""
        self._tools[spec.name] = spec

    def gemini_tools(self) -> list[dict[str, Any]]:
        """Return all registered tools in Gemini Interactions API format."""
        return [spec.to_gemini_tool() for spec in self._tools.values()]

    def openai_tools(self) -> list[dict[str, Any]]:
        """Return all registered tools in OpenAI/Ollama format."""
        return [spec.to_openai_tool() for spec in self._tools.values()]

    def execute(self, name: str, arguments: dict[str, Any] | str | None) -> dict[str, Any]:
        """Execute a named tool with parsed arguments and return a JSON-safe dict."""
        spec = self._tools.get(name)
        if spec is None:
            return {"ok": False, "error": f"Unknown action: {name}"}

        if arguments is None:
            parsed_args: dict[str, Any] = {}
        elif isinstance(arguments, str):
            try:
                parsed_args = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return {"ok": False, "error": f"Invalid JSON arguments: {exc}"}
        elif isinstance(arguments, dict):
            parsed_args = arguments
        else:
            return {"ok": False, "error": "Arguments must be a JSON object."}

        try:
            result = spec.handler(**parsed_args)
        except TypeError as exc:
            result = {"ok": False, "error": f"Invalid arguments for {name}: {exc}"}
        except Exception as exc:  # noqa: BLE001 - surface clean tool error to the model
            result = {"ok": False, "error": str(exc)}

        if isinstance(result, dict) and result.get("ok") is False:
            print(f"[ToolError] {name}: {result.get('error')}", file=sys.stderr)
        return result

    def _resolve_workspace_path(self, raw_path: str, must_stay_inside: bool = False) -> Path:
        candidate = Path(raw_path)
        resolved = (
            (self.workspace_dir / candidate).resolve()
            if not candidate.is_absolute()
            else candidate.resolve()
        )
        if must_stay_inside:
            try:
                resolved.relative_to(self.workspace_dir)
            except ValueError as exc:
                raise ValueError(
                    f"Path '{raw_path}' escapes workspace '{self.workspace_dir}'."
                ) from exc
        return resolved

    # ---- Built-in handlers ----

    def _get_current_datetime(self) -> dict[str, Any]:
        now = datetime.now().astimezone()
        return {
            "ok": True,
            "iso": now.isoformat(timespec="seconds"),
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "weekday": now.strftime("%A"),
            "timezone": str(now.tzinfo),
        }

    def _get_system_info(self) -> dict[str, Any]:
        usage = shutil.disk_usage(self.workspace_dir)
        return {
            "ok": True,
            "os": platform.system(),
            "os_release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "workspace_dir": str(self.workspace_dir),
            "disk_free_gb": round(usage.free / (1024**3), 2),
        }

    def _remember_fact(self, key: str, value: str) -> dict[str, Any]:
        entry = self.memory.remember_fact(key=key, value=value)
        return {"ok": True, "saved": entry}

    def _recall_memory(self, query: str = "") -> dict[str, Any]:
        facts = self.memory.search_facts(query=query)
        return {"ok": True, "count": len(facts), "facts": facts}

    def _forget_fact(self, key: str) -> dict[str, Any]:
        removed = self.memory.forget_fact(key=key)
        return {"ok": True, "removed": removed, "key": key.strip().lower()}

    def _add_note(
        self,
        title: str,
        content: str = "",
        kind: str = "note",
        due: str | None = None,
    ) -> dict[str, Any]:
        entry = self.memory.add_note(title=title, content=content, kind=kind, due=due)
        return {"ok": True, "item": entry}

    def _list_notes(
        self,
        kind: str | None = None,
        include_done: bool = True,
    ) -> dict[str, Any]:
        items = self.memory.list_notes(kind=kind, include_done=include_done)
        return {"ok": True, "count": len(items), "items": items}

    def _complete_note(self, note_id: int) -> dict[str, Any]:
        updated = self.memory.complete_note(note_id=int(note_id))
        if updated is None:
            return {"ok": False, "error": f"No note or task found with id {note_id}."}
        return {"ok": True, "item": updated}

    def _delete_note(self, note_id: int) -> dict[str, Any]:
        deleted = self.memory.delete_note(note_id=int(note_id))
        return {"ok": deleted, "note_id": int(note_id)}

    def _list_directory(self, path: str = ".") -> dict[str, Any]:
        target = self._resolve_workspace_path(path, must_stay_inside=False)
        if not target.exists():
            return {"ok": False, "error": f"Directory not found: {target}"}
        if not target.is_dir():
            return {"ok": False, "error": f"Not a directory: {target}"}

        entries = []
        for child in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            entries.append(
                {
                    "name": child.name,
                    "type": "dir" if child.is_dir() else "file",
                    "size_bytes": child.stat().st_size if child.is_file() else None,
                }
            )
            if len(entries) >= 100:
                break
        return {"ok": True, "path": str(target), "entries": entries}

    def _read_text_file(self, path: str, max_chars: int = 8000) -> dict[str, Any]:
        target = self._resolve_workspace_path(path, must_stay_inside=False)
        if not target.exists() or not target.is_file():
            return {"ok": False, "error": f"File not found: {target}"}
        text = target.read_text(encoding="utf-8", errors="replace")
        truncated = len(text) > max_chars
        return {
            "ok": True,
            "path": str(target),
            "truncated": truncated,
            "content": text[:max_chars],
        }

    def _write_text_file(
        self,
        path: str,
        content: str,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        target = self._resolve_workspace_path(path, must_stay_inside=True)
        if target.exists() and not overwrite:
            return {
                "ok": False,
                "error": f"File already exists: {target}. Pass overwrite=true to replace it.",
            }
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "path": str(target), "bytes_written": len(content.encode("utf-8"))}

    def _open_url(self, url: str) -> dict[str, Any]:
        parsed = urllib.parse.urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return {"ok": False, "error": "Only valid http:// or https:// URLs are allowed."}
        opened = webbrowser.open(url.strip())
        return {"ok": opened, "url": url.strip()}

    def _open_application(self, app_name: str) -> dict[str, Any]:
        normalized = app_name.strip().lower()
        target = _WINDOWS_APP_MAP.get(normalized)
        if target is None:
            allowed = ", ".join(sorted(_WINDOWS_APP_MAP.keys()))
            return {
                "ok": False,
                "error": f"Unsupported app '{app_name}'. Supported shortcuts: {allowed}",
            }
        if platform.system() == "Windows":
            if target.endswith(":"):
                os.startfile(target)  # noqa: S606 - allowlisted ms-settings URI
            else:
                subprocess.Popen([target], shell=False)
            return {"ok": True, "launched": target}
        return {"ok": False, "error": f"App launcher only configured for Windows, not {platform.system()}."}

    @staticmethod
    def _ssl_context() -> ssl.SSLContext:
        try:
            import certifi

            return ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            return ssl.create_default_context()

    def _http_get_text(self, url: str, timeout: int = 10) -> str:
        headers = {
            "User-Agent": "PersonalAssistantAI/1.0 (https://localhost; local-assistant@example.com)",
            "Accept": "application/json, application/xml, text/xml, text/html, */*",
        }
        try:
            import httpx2

            with httpx2.Client(
                timeout=float(timeout),
                follow_redirects=True,
                verify=self._ssl_context(),
            ) as client:
                resp = client.get(url, headers=headers)
                resp.raise_for_status()
                return resp.text[:300_000]
        except ImportError:
            pass

        try:
            import requests

            resp = requests.get(url, headers=headers, timeout=timeout)
            resp.raise_for_status()
            return resp.text[:300_000]
        except ImportError:
            pass

        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout, context=self._ssl_context()) as resp:
            raw = resp.read(300_000)
            charset = resp.headers.get_content_charset() or "utf-8"
            return raw.decode(charset, errors="replace")

    def _fetch_webpage_text(self, url: str, max_chars: int = 6000) -> dict[str, Any]:
        parsed = urllib.parse.urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return {"ok": False, "error": "Only valid http:// or https:// URLs are allowed."}
        try:
            html_text = self._http_get_text(url.strip(), timeout=12)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {"ok": False, "error": f"Failed to fetch URL: {exc}"}

        parser = _TextExtractor()
        parser.feed(html_text)
        extracted = parser.get_text()
        return {
            "ok": True,
            "url": url.strip(),
            "truncated": len(extracted) > max_chars,
            "text": extracted[:max_chars],
        }

    def _web_search(self, query: str, max_results: int = 5) -> dict[str, Any]:
        """Search current news and knowledge using Google News RSS, Wikipedia, and DuckDuckGo."""
        cleaned = query.strip()
        if not cleaned:
            return {"ok": False, "error": "Search query must not be empty."}
        limit = max(1, min(int(max_results), 8))
        results: list[dict[str, str]] = []
        errors: list[str] = []

        # 1. Google News RSS (fast, current headlines + dates, no API key required)
        try:
            rss_url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
                {"q": cleaned, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"}
            )
            xml_text = self._http_get_text(rss_url, timeout=10)
            root = ET.fromstring(xml_text)
            for item in root.findall("./channel/item")[:limit]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub_date = (item.findtext("pubDate") or "").strip()
                if title:
                    results.append(
                        {
                            "source": "news",
                            "title": title,
                            "published": pub_date,
                            "url": link,
                        }
                    )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"news: {exc}")

        # 2. Wikipedia search + top page summary
        try:
            wiki_url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
                {
                    "action": "query",
                    "list": "search",
                    "format": "json",
                    "srlimit": min(limit, 3),
                    "srsearch": cleaned,
                }
            )
            wiki_data = json.loads(self._http_get_text(wiki_url, timeout=10))
            hits = (wiki_data.get("query") or {}).get("search") or []
            for idx, item in enumerate(hits):
                title = str(item.get("title") or "")
                snippet = html.unescape(re.sub(r"<[^>]+>", "", str(item.get("snippet") or ""))).strip()
                if idx == 0 and title:
                    try:
                        summary_url = (
                            "https://en.wikipedia.org/api/rest_v1/page/summary/"
                            + urllib.parse.quote(title.replace(" ", "_"))
                        )
                        summary_data = json.loads(self._http_get_text(summary_url, timeout=8))
                        extract = str(summary_data.get("extract") or "").strip()
                        if extract:
                            snippet = extract[:800]
                    except Exception:  # noqa: BLE001
                        pass
                results.append(
                    {
                        "source": "wikipedia",
                        "title": title,
                        "snippet": snippet,
                        "url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                    }
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"wikipedia: {exc}")

        # 3. DuckDuckGo Instant Answer JSON fallback if still empty
        if not results:
            try:
                ddg_url = "https://api.duckduckgo.com/?" + urllib.parse.urlencode(
                    {"q": cleaned, "format": "json", "no_html": 1, "skip_disambig": 1}
                )
                ddg = json.loads(self._http_get_text(ddg_url, timeout=10))
                abstract = str(ddg.get("AbstractText") or "").strip()
                if abstract:
                    results.append(
                        {
                            "source": "duckduckgo",
                            "title": str(ddg.get("Heading") or cleaned),
                            "snippet": abstract,
                            "url": str(ddg.get("AbstractURL") or ""),
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"duckduckgo: {exc}")

        if not results:
            return {
                "ok": False,
                "error": "All web search sources failed: " + "; ".join(errors or ["no results"]),
            }

        return {"ok": True, "query": cleaned, "count": len(results), "results": results}

    def _register_builtin_tools(self) -> None:
        specs = [
            ToolSpec(
                name="get_current_datetime",
                description="Get the current local date, time, day of the week, and timezone.",
                parameters={"type": "object", "properties": {}},
                handler=self._get_current_datetime,
            ),
            ToolSpec(
                name="get_system_info",
                description="Get OS version, Python version, workspace path, and free disk space.",
                parameters={"type": "object", "properties": {}},
                handler=self._get_system_info,
            ),
            ToolSpec(
                name="remember_fact",
                description="Save a persistent user preference, fact, or personal detail to long-term memory.",
                parameters={
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "Short descriptive key, e.g. 'preferred_language' or 'name'."},
                        "value": {"type": "string", "description": "Fact or preference value to store."},
                    },
                    "required": ["key", "value"],
                },
                handler=self._remember_fact,
            ),
            ToolSpec(
                name="recall_memory",
                description="Search saved long-term facts and user preferences. Leave query empty to list all.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Optional search keyword."},
                    },
                },
                handler=self._recall_memory,
            ),
            ToolSpec(
                name="forget_fact",
                description="Remove a saved fact from long-term memory by its exact key.",
                parameters={
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "Fact key to delete."},
                    },
                    "required": ["key"],
                },
                handler=self._forget_fact,
            ),
            ToolSpec(
                name="add_note",
                description="Save a note or task/reminder in persistent storage.",
                parameters={
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "Short title of the note or task."},
                        "content": {"type": "string", "description": "Optional detailed body text."},
                        "kind": {
                            "type": "string",
                            "enum": ["note", "task"],
                            "description": "Use 'task' for actionable items/reminders, or 'note' for reference info.",
                        },
                        "due": {"type": "string", "description": "Optional due date/time text for tasks."},
                    },
                    "required": ["title"],
                },
                handler=self._add_note,
            ),
            ToolSpec(
                name="list_notes",
                description="List saved notes and/or tasks.",
                parameters={
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": ["note", "task"], "description": "Optional filter by kind."},
                        "include_done": {"type": "boolean", "description": "Whether to include completed tasks."},
                    },
                },
                handler=self._list_notes,
            ),
            ToolSpec(
                name="complete_note",
                description="Mark a saved task or note as done by its numeric ID.",
                parameters={
                    "type": "object",
                    "properties": {
                        "note_id": {"type": "integer", "description": "Numeric ID of the note/task."},
                    },
                    "required": ["note_id"],
                },
                handler=self._complete_note,
            ),
            ToolSpec(
                name="delete_note",
                description="Delete a saved note or task by its numeric ID.",
                parameters={
                    "type": "object",
                    "properties": {
                        "note_id": {"type": "integer", "description": "Numeric ID of the note/task."},
                    },
                    "required": ["note_id"],
                },
                handler=self._delete_note,
            ),
            ToolSpec(
                name="list_directory",
                description="List files and folders inside a directory (defaults to the workspace root).",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative or absolute directory path."},
                    },
                },
                handler=self._list_directory,
            ),
            ToolSpec(
                name="read_text_file",
                description="Read a text file from disk.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "File path to read."},
                        "max_chars": {"type": "integer", "description": "Maximum characters to return (default 8000)."},
                    },
                    "required": ["path"],
                },
                handler=self._read_text_file,
            ),
            ToolSpec(
                name="write_text_file",
                description="Write a text file inside the project workspace directory.",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative path inside the workspace."},
                        "content": {"type": "string", "description": "Text content to write."},
                        "overwrite": {"type": "boolean", "description": "Allow replacing an existing file."},
                    },
                    "required": ["path", "content"],
                },
                handler=self._write_text_file,
            ),
            ToolSpec(
                name="open_url",
                description="Open an http:// or https:// URL in the user's default web browser.",
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "Full URL starting with http:// or https://."},
                    },
                    "required": ["url"],
                },
                handler=self._open_url,
            ),
            ToolSpec(
                name="open_application",
                description=(
                    "Launch a common Windows application by shortcut name "
                    "(notepad, calculator, explorer, paint, cmd, powershell, terminal, vscode, edge, chrome, settings)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "app_name": {"type": "string", "description": "Shortcut name of the application."},
                    },
                    "required": ["app_name"],
                },
                handler=self._open_application,
            ),
            ToolSpec(
                name="fetch_webpage_text",
                description="Fetch an http:// or https:// webpage and extract its readable text content.",
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "Webpage URL to fetch."},
                        "max_chars": {"type": "integer", "description": "Maximum characters to return (default 6000)."},
                    },
                    "required": ["url"],
                },
                handler=self._fetch_webpage_text,
            ),
            ToolSpec(
                name="web_search",
                description=(
                    "Search the live web for current news, officeholders, weather, prices, "
                    "recent events, or up-to-date facts."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query keywords."},
                        "max_results": {"type": "integer", "description": "Number of results (1-8, default 5)."},
                    },
                    "required": ["query"],
                },
                handler=self._web_search,
            ),
        ]
        for spec in specs:
            self.register(spec)
