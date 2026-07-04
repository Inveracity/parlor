"""Persistent notepad storage for Parlor."""

import json
import threading
from pathlib import Path

NOTES_DIR = Path.home() / ".parlor"
NOTES_FILE = NOTES_DIR / "notes.json"
_notes_lock = threading.Lock()


def load() -> list[dict]:
    if NOTES_FILE.exists():
        try:
            with _notes_lock:
                return json.loads(NOTES_FILE.read_text())
        except (json.JSONDecodeError, OSError):
            pass
    return []


def save(notes: list[dict]):
    with _notes_lock:
        NOTES_DIR.mkdir(parents=True, exist_ok=True)
        NOTES_FILE.write_text(json.dumps(notes, indent=2, ensure_ascii=False))
