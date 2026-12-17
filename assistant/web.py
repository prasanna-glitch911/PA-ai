"""Cosmic glassmorphic Web UI server with SSE streaming and live HTML reload."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse
import webbrowser

from .brain import AssistantBrain, DEFAULT_MODELS
from .memory import MemoryStore


UI_HTML_PATH = Path(__file__).with_name("ui.html")


def _get_ui_mtime() -> float:
    """Return modification timestamp of ui.html so edits appear immediately on refresh."""
    try:
        return UI_HTML_PATH.stat().st_mtime
    except OSError:
        return 0.0


_SPEAK_LOCK = threading.Lock()
_ACTIVE_TTS_PROC: subprocess.Popen[bytes] | None = None


def _stop_local_speech() -> None:
    """Stop any currently playing backend TTS subprocess."""
    global _ACTIVE_TTS_PROC  # noqa: PLW0603
    with _SPEAK_LOCK:
        proc = _ACTIVE_TTS_PROC
        _ACTIVE_TTS_PROC = None
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _speak_local(text: str) -> tuple[bool, str]:
    """Speak text aloud on the host PC using an interruptible process."""
    global _ACTIVE_TTS_PROC  # noqa: PLW0603
    cleaned = text.strip()
    if not cleaned:
        return True, "empty"

    _stop_local_speech()

    if platform.system() == "Windows":
        env = os.environ.copy()
        env["ASSISTANT_TTS_TEXT"] = cleaned
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-Command",
                    (
                        "Add-Type -AssemblyName System.Speech; "
                        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                        "$s.Speak($env:ASSISTANT_TTS_TEXT)"
                    ),
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=creationflags,
            )
            with _SPEAK_LOCK:
                _ACTIVE_TTS_PROC = proc
            proc.wait()
            with _SPEAK_LOCK:
                if _ACTIVE_TTS_PROC is proc:
                    _ACTIVE_TTS_PROC = None
            return proc.returncode == 0, "System.Speech"
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)

    try:
        import pyttsx3

        eng = pyttsx3.init()
        eng.say(cleaned)
        eng.runAndWait()
        return True, "pyttsx3"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def create_web_server(
    brain: AssistantBrain,
    memory: MemoryStore,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create the local HTTP server for the assistant Web UI."""
    brain_lock = threading.Lock()
    boot_id = str(time.time_ns())

    class AssistantHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            data = json.loads(raw) if raw else {}
            return data if isinstance(data, dict) else {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = UI_HTML_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/ping":
                self._send_json(
                    HTTPStatus.OK,
                    {"boot_id": boot_id, "ui_mtime": _get_ui_mtime()},
                )
                return

            if parsed.path == "/api/state":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "provider": brain.provider,
                        "model": brain.model,
                        "reasoning": brain.reasoning_enabled,
                        "default_models": DEFAULT_MODELS,
                        "facts": memory.get_all_facts(),
                        "notes": memory.list_notes(),
                        "active_chat_id": memory.get_active_chat_id(),
                        "chats": memory.list_chats(),
                        "history": memory.get_history(),
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            data = self._read_json()

            if parsed.path == "/api/config":
                try:
                    with brain_lock:
                        if "provider" in data or "model" in data:
                            provider = str(data.get("provider") or brain.provider)
                            model = data.get("model") or None
                            brain.set_provider(provider, model=model)
                        if "reasoning" in data:
                            brain.reasoning_enabled = bool(data["reasoning"])
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "provider": brain.provider,
                            "model": brain.model,
                            "reasoning": brain.reasoning_enabled,
                        },
                    )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if parsed.path in {"/api/clear", "/api/chats/new"}:
                with brain_lock:
                    brain.reset_conversation()
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if parsed.path == "/api/chats/select":
                chat_id = str(data.get("id") or "").strip()
                with brain_lock:
                    chat = memory.select_chat(chat_id)
                if chat is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Chat not found."})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "chat": chat})
                return

            if parsed.path == "/api/notes":
                title = str(data.get("title") or "").strip()
                if not title:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Title is required."})
                    return
                item = memory.add_note(
                    title=title,
                    content=str(data.get("content") or ""),
                    kind=str(data.get("kind") or "task"),
                    due=data.get("due"),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "item": item})
                return

            if parsed.path == "/api/notes/complete":
                note_id = int(data.get("id", 0))
                item = memory.complete_note(note_id)
                if item is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Note not found."})
                    return
                self._send_json(HTTPStatus.OK, {"ok": True, "item": item})
                return

            if parsed.path == "/api/speak":
                text = str(data.get("text") or "").strip()
                if not text:
                    self._send_json(HTTPStatus.OK, {"ok": True})
                    return
                ok, backend = _speak_local(text)
                self._send_json(HTTPStatus.OK, {"ok": ok, "backend": backend})
                return

            if parsed.path == "/api/speak/stop":
                _stop_local_speech()
                self._send_json(HTTPStatus.OK, {"ok": True})
                return

            if parsed.path == "/api/chat":
                message = str(data.get("message") or "").strip()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def send_event(payload: dict[str, Any]) -> None:
                    line = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()

                if not message:
                    send_event({"type": "done", "text": "", "model": brain.model})
                    return

                try:
                    with brain_lock:
                        for event in brain.stream_respond(message):
                            send_event(event)
                except Exception as exc:  # noqa: BLE001
                    send_event({"type": "error", "error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/api/memory":
                key = (qs.get("key") or [""])[0]
                removed = memory.forget_fact(key)
                self._send_json(HTTPStatus.OK, {"ok": removed})
                return
            if parsed.path == "/api/notes":
                raw_id = (qs.get("id") or ["0"])[0]
                removed = memory.delete_note(int(raw_id))
                self._send_json(HTTPStatus.OK, {"ok": removed})
                return
            if parsed.path == "/api/chats":
                chat_id = (qs.get("id") or [""])[0]
                with brain_lock:
                    removed = memory.delete_chat(chat_id)
                self._send_json(HTTPStatus.OK, {"ok": removed})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return ThreadingHTTPServer((host, port), AssistantHandler)


def run_web_ui(
    brain: AssistantBrain,
    memory: MemoryStore,
    host: str = "127.0.0.1",
    port: int = 8000,
    open_browser: bool = True,
) -> None:
    """Start the Web UI server and block until Ctrl+C."""
    url = f"http://{host}:{port}"
    try:
        with socket.create_connection((host, port), timeout=0.3):
            print(f"Web UI is already running at {url}. Opening in browser...")
            if open_browser:
                webbrowser.open(url)
            return
    except OSError:
        pass

    try:
        server = create_web_server(brain=brain, memory=memory, host=host, port=port)
    except OSError as exc:
        print(f"Port {port} is already in use ({exc}). Opening {url} instead.")
        if open_browser:
            webbrowser.open(url)
        return

    print(f"Web UI running at {url} (provider={brain.provider}, model={brain.model})")
    print("Press Ctrl+C to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nWeb UI stopped.")
    finally:
        server.server_close()
