"""Interactive CLI, Web UI, and voice entry point for PersonalAssistantAI."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import time
from typing import Any
import webbrowser

from assistant import ActionRegistry, AssistantBrain, MemoryStore, run_web_ui


PROJECT_ROOT = Path(__file__).resolve().parent


def _load_env_file(env_path: Path) -> None:
    """Load key=value pairs from .env if present, without overriding existing env vars."""
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
        return
    except ImportError:
        pass

    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class VoiceIO:
    """Optional microphone input and text-to-speech output wrapper."""

    def __init__(self) -> None:
        self._tts_engine: Any = None
        self._use_windows_speech_fallback = False

    def check_available(self) -> tuple[bool, str]:
        missing: list[str] = []
        try:
            import speech_recognition  # noqa: F401
        except ImportError:
            missing.append("SpeechRecognition")
        try:
            import pyaudio  # noqa: F401
        except ImportError:
            missing.append("PyAudio (needed for CLI microphone: python -m pip install pyaudio)")
        if missing:
            return False, "Missing voice package(s): " + "; ".join(missing)
        return True, "Voice mode ready (mic + TTS)."

    def _speak_windows_fallback(self, text: str) -> None:
        env = os.environ.copy()
        env["ASSISTANT_TTS_TEXT"] = text
        subprocess.run(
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
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

    def speak(self, text: str) -> bool:
        """Speak text aloud. Returns True if TTS succeeded."""
        if not text:
            return True
        if not self._use_windows_speech_fallback:
            try:
                import pyttsx3

                if self._tts_engine is None:
                    self._tts_engine = pyttsx3.init()
                self._tts_engine.say(text)
                self._tts_engine.runAndWait()
                return True
            except Exception as exc:  # noqa: BLE001 - fall back to System.Speech on Windows
                if platform.system() != "Windows":
                    print(f"[Voice TTS warning: {exc}]")
                    return False
                self._use_windows_speech_fallback = True

        try:
            self._speak_windows_fallback(text)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"[Voice TTS warning: {exc}]")
            return False

    def listen(self) -> str | None:
        try:
            import speech_recognition as sr

            recognizer = sr.Recognizer()
            with sr.Microphone() as source:
                print("Listening... (speak now)")
                recognizer.adjust_for_ambient_noise(source, duration=0.4)
                audio = recognizer.listen(source, timeout=8, phrase_time_limit=15)
            text = recognizer.recognize_google(audio)
            print(f"You (voice): {text}")
            return text
        except Exception as exc:  # noqa: BLE001
            print(f"[Voice input fallback -> type instead: {exc}]")
            return None

    def run_diagnostics(self, test_mic: bool = True) -> dict[str, Any]:
        """Verify TTS playback and microphone availability."""
        report: dict[str, Any] = {"tts_ok": False, "mic_ok": False, "microphones": []}

        print("[1/2] Testing Text-to-Speech output...")
        tts_ok = self.speak("Personal Assistant voice test succeeded.")
        report["tts_ok"] = tts_ok
        backend = "Windows System.Speech" if self._use_windows_speech_fallback else "pyttsx3"
        print(f"  TTS result: {'ok' if tts_ok else 'failed'} (backend={backend})")

        print("[2/2] Checking CLI microphone...")
        try:
            import speech_recognition as sr

            mics = sr.Microphone.list_microphone_names()
            report["microphones"] = mics
            print(f"  Found {len(mics)} microphone(s): {mics[:5]}")
            if test_mic and mics:
                print("  Speak a short phrase within 5 seconds to test speech recognition...")
                heard = self.listen()
                report["mic_ok"] = heard is not None
                report["transcript"] = heard
        except Exception as exc:  # noqa: BLE001
            print(f"  Microphone unavailable in CLI: {exc}")
            print("  Tip: Install PyAudio (`python -m pip install pyaudio`) or use `python main.py --web` for browser mic.")

        return report


def _print_help() -> None:
    print(
        "\nCommands:\n"
        "  /help                         Show this help message\n"
        "  /memory                       Show saved facts & preferences\n"
        "  /notes                        Show saved notes & tasks\n"
        "  /clear                        Reset conversation history\n"
        "  /provider <name> [model]      Switch backend (gemini, ollama, openai)\n"
        "  /voice                        Toggle voice mode on/off\n"
        "  /voice-test                   Run TTS & microphone diagnostics\n"
        "  /exit                         Quit the assistant\n"
    )


def _print_memory(memory: MemoryStore) -> None:
    facts = memory.get_all_facts()
    if not facts:
        print("\nNo saved facts yet.\n")
        return
    print("\nSaved facts:")
    for key, entry in sorted(facts.items()):
        print(f"  - {key}: {entry.get('value', '')}")
    print()


def _print_notes(memory: MemoryStore) -> None:
    items = memory.list_notes()
    if not items:
        print("\nNo saved notes or tasks yet.\n")
        return
    print("\nNotes & tasks:")
    for item in items:
        status = "done" if item.get("done") else "open"
        due = f" | due: {item['due']}" if item.get("due") else ""
        print(f"  [#{item['id']}] ({item['kind']}, {status}{due}) {item['title']}")
        if item.get("content"):
            print(f"      {item['content']}")
    print()


def _on_tool_call(name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
    status = "ok" if result.get("ok", True) else f"error: {result.get('error', 'failed')}"
    print(f"  [Action] {name}({args}) -> {status}")


def _run_turn(
    brain: AssistantBrain,
    user_text: str,
    stream: bool = True,
    prefix_assistant: bool = True,
) -> str:
    """Execute one turn (streaming or non-streaming) and print output to the terminal."""
    if not stream:
        reply = brain.respond(user_text, on_tool_call=_on_tool_call)
        if prefix_assistant:
            print(f"\nAssistant: {reply}\n")
        else:
            print(reply)
        return reply

    started_text = False
    final_reply = ""
    for event in brain.stream_respond(user_text):
        ev_type = event.get("type")
        if ev_type == "action":
            if started_text:
                print()
                started_text = False
            _on_tool_call(event["name"], event["args"], event["result"])
        elif ev_type == "text":
            if not started_text:
                if prefix_assistant:
                    print("\nAssistant: ", end="", flush=True)
                started_text = True
            print(event["text"], end="", flush=True)
        elif ev_type == "done":
            final_reply = event.get("text", "")

    if started_text:
        print("\n" if prefix_assistant else "")
    elif final_reply:
        if prefix_assistant:
            print(f"\nAssistant: {final_reply}\n")
        else:
            print(final_reply)
    return final_reply


def _handle_command(
    raw: str,
    brain: AssistantBrain,
    memory: MemoryStore,
    voice: VoiceIO,
    voice_enabled: bool,
) -> tuple[bool, bool]:
    """Handle a slash command. Returns (should_continue, new_voice_enabled)."""
    parts = raw.strip().split()
    cmd = parts[0].lower()

    if cmd in {"/exit", "/quit"}:
        print("Goodbye!")
        return False, voice_enabled
    if cmd == "/help":
        _print_help()
    elif cmd == "/memory":
        _print_memory(memory)
    elif cmd == "/notes":
        _print_notes(memory)
    elif cmd == "/clear":
        brain.reset_conversation()
        print("Conversation history cleared.\n")
    elif cmd == "/provider":
        if len(parts) < 2:
            print(f"Current provider: {brain.provider} ({brain.model})\n")
        else:
            new_provider = parts[1]
            new_model = parts[2] if len(parts) > 2 else None
            try:
                brain.set_provider(new_provider, model=new_model)
                print(f"Switched to {brain.provider} ({brain.model}).\n")
            except ValueError as exc:
                print(f"{exc}\n")
    elif cmd == "/voice":
        if voice_enabled:
            print("Voice mode disabled.\n")
            return True, False
        ok, msg = voice.check_available()
        print(f"{msg}\n")
        return True, ok
    elif cmd == "/voice-test":
        voice.run_diagnostics(test_mic=True)
        print()
    else:
        print(f"Unknown command: {cmd}. Type /help for options.\n")

    return True, voice_enabled


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PersonalAssistantAI CLI & Web UI")
    parser.add_argument(
        "--provider",
        choices=["gemini", "openai", "ollama"],
        default=None,
        help="LLM provider to use (default: gemini or ASSISTANT_PROVIDER env var).",
    )
    parser.add_argument("--model", default=None, help="Override the model name.")
    parser.add_argument("--voice", action="store_true", help="Enable microphone & TTS voice mode.")
    parser.add_argument("--test-voice", action="store_true", help="Run TTS and microphone voice test.")
    parser.add_argument("--web", action="store_true", help="Launch the local Web UI server.")
    parser.add_argument("--port", type=int, default=8000, help="Port for --web mode (default: 8000).")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open browser in --web mode.")
    parser.add_argument("--no-reload", action="store_true", help="Disable auto-reload on code edits in --web mode.")
    parser.add_argument("--no-stream", action="store_true", help="Disable streaming replies in CLI.")
    parser.add_argument("--once", default=None, help="Run a single prompt and exit.")
    return parser.parse_args(argv)


def _ensure_stdio_streams() -> None:
    """Redirect stdout/stderr to data/web.log when launched windowless via pythonw.exe."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    log_dir = PROJECT_ROOT / "data"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = (log_dir / "web.log").open("a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = log_file
    if sys.stderr is None:
        sys.stderr = log_file


def _snapshot_watched_mtimes() -> dict[Path, float]:
    """Capture modification times for project Python and env files."""
    files: list[Path] = [
        PROJECT_ROOT / "main.py",
        PROJECT_ROOT / ".env",
        PROJECT_ROOT / "key.env",
        *(PROJECT_ROOT / "assistant").glob("*.py"),
    ]
    return {
        path: path.stat().st_mtime
        for path in files
        if path.exists()
    }


def _run_web_with_reload(args: argparse.Namespace) -> None:
    """Run the Web UI in a child process and restart it automatically on file edits."""
    url = f"http://127.0.0.1:{args.port}"
    try:
        with socket.create_connection(("127.0.0.1", args.port), timeout=0.3):
            print(f"Web UI is already running at {url}. Opening in browser...")
            if not args.no_open:
                webbrowser.open(url)
            return
    except OSError:
        pass

    base_cmd = [sys.executable, str(PROJECT_ROOT / "main.py"), "--web", "--no-reload", "--port", str(args.port)]
    if args.provider:
        base_cmd.extend(["--provider", args.provider])
    if args.model:
        base_cmd.extend(["--model", args.model])

    creationflags = 0
    if platform.system() == "Windows" and sys.executable.lower().endswith("pythonw.exe"):
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def spawn(open_browser: bool) -> subprocess.Popen[bytes]:
        cmd = list(base_cmd)
        if not open_browser:
            cmd.append("--no-open")
        return subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), creationflags=creationflags)

    def wait_for_port_free() -> None:
        deadline = time.time() + 5.0
        while time.time() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", args.port), timeout=0.15):
                    time.sleep(0.15)
            except OSError:
                return

    mtimes = _snapshot_watched_mtimes()
    proc = spawn(open_browser=not args.no_open)

    try:
        while True:
            time.sleep(1.0)
            if proc.poll() is not None:
                break
            current = _snapshot_watched_mtimes()
            if current != mtimes:
                mtimes = current
                print("[Reload] File change detected, restarting Web UI...")
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                wait_for_port_free()
                proc = spawn(open_browser=False)
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
        print("\nWeb UI stopped.")


def main(argv: list[str] | None = None) -> int:
    _ensure_stdio_streams()
    _load_env_file(PROJECT_ROOT / ".env")
    _load_env_file(PROJECT_ROOT / "key.env")
    args = _parse_args(argv)

    if args.web and not args.no_reload:
        _run_web_with_reload(args)
        return 0

    memory = MemoryStore(data_dir=PROJECT_ROOT / "data")
    actions = ActionRegistry(memory=memory, workspace_dir=PROJECT_ROOT)
    brain = AssistantBrain(
        memory=memory,
        actions=actions,
        provider=args.provider,
        model=args.model,
    )

    voice = VoiceIO()
    if args.test_voice:
        voice.run_diagnostics(test_mic=True)
        return 0

    if args.web:
        run_web_ui(
            brain=brain,
            memory=memory,
            port=args.port,
            open_browser=not args.no_open,
        )
        return 0

    voice_enabled = False
    if args.voice:
        ok, msg = voice.check_available()
        voice_enabled = ok
        print(msg)

    stream = not args.no_stream

    if args.once:
        try:
            print("Thinking...", flush=True)
            reply = _run_turn(brain, args.once, stream=stream, prefix_assistant=False)
            if voice_enabled:
                voice.speak(reply)
            return 0
        except Exception as exc:  # noqa: BLE001
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    print(
        f"PersonalAssistantAI ready | provider={brain.provider} | model={brain.model} | stream={stream}"
    )
    if brain.provider == "gemini" and not (
        os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    ):
        print("Note: GEMINI_API_KEY is not set yet. Set it in your environment or .env file.")
    print("Type a message or /help for commands.\n")

    while True:
        user_text: str | None = None
        if voice_enabled:
            user_text = voice.listen()

        if user_text is None:
            try:
                user_text = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

        if not user_text:
            continue

        if user_text.startswith("/"):
            should_continue, voice_enabled = _handle_command(
                user_text, brain, memory, voice, voice_enabled
            )
            if not should_continue:
                break
            continue

        try:
            print("Thinking...", flush=True)
            reply = _run_turn(brain, user_text, stream=stream, prefix_assistant=True)
            if voice_enabled:
                voice.speak(reply)
        except Exception as exc:  # noqa: BLE001
            print(f"\n[Error] {exc}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
