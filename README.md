# PersonalAssistantAI

A local personal AI assistant with persistent memory, notes/tasks, live web search, streaming replies, voice I/O, and a browser Web UI.

## Features
- **Multi-backend AI (`assistant/brain.py`)**: Google Gemini Interactions API (`gemini-4-hydrogen`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemini-4-neon`, `gemini-4-carbon`) with automatic `503`/`429` fallback, plus local Ollama and OpenAI support.
- **Persistent Memory & Threads (`assistant/memory.py`)**: Saves long-term facts, notes/tasks, and separate chat threads in `data/`.
- **Local Actions & Web Search (`assistant/actions.py`)**: Date/time, system info, notes/tasks, workspace file read/write, Windows app/URL launchers, and multi-source `web_search`.
- **Web UI (`assistant/web.py`, `assistant/ui.html`)**: Streaming SSE chat, saved **Recent** chats, **Memory** & **Notes** modals, file drag-and-drop, reasoning toggle, browser mic input, and text-to-speech (`Speak` / `Stop`).
- **One-Click Launcher**: `start_web.vbs` launches the Web UI silently without keeping a Command Prompt window open.

## Quick Setup (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` (or `key.env`) and add your `GEMINI_API_KEY`.

## Usage

- **Web UI (windowless launcher):** Double-click `start_web.vbs` (opens `http://127.0.0.1:8000`)
- **Web UI (terminal):** `python main.py --web`
- **Interactive CLI:** `python main.py`
- **Voice diagnostics:** `python main.py --test-voice`
