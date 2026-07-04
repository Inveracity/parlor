"""LLM-callable tool functions for Parlor."""

from datetime import datetime

import notes


def _sanitize(s: str) -> str:
    return s.replace('<|"|>', "").replace("{", "").replace("}", "").replace("\n", " ").replace("\r", "").strip()


class ConversationTools:
    """Container for LLM-callable tool functions with shared result state."""

    def __init__(self):
        self.transcription = ""
        self.response = ""
        self.saved_note = ""

    def reset(self):
        self.transcription = ""
        self.response = ""
        self.saved_note = ""

    def respond_to_user(self, transcription: str, response: str) -> str:
        """Respond to the user's voice message.

        Args:
            transcription: Exact transcription of what the user said in the audio.
            response: Your conversational response to the user. Keep it to 1-4 short sentences.
        """
        self.transcription = transcription
        self.response = response
        return "OK"

    def write_note(self, content: str) -> str:
        """Save a note to the user's persistent notepad.

        Args:
            content: The note text to save.
        """
        content = _sanitize(content)
        all_notes = notes.load()
        all_notes.append({"content": content, "timestamp": datetime.now().isoformat()})
        notes.save(all_notes)
        self.saved_note = content
        return f"Saved: {content}"

    def list_notes(self, query: str = "") -> str:
        """Retrieve all saved notes from the notepad.

        Args:
            query: Optional filter text to search notes by (unused, kept for tool schema compatibility).
        """
        del query
        all_notes = notes.load()
        if not all_notes:
            return "No notes saved yet."
        return _sanitize("; ".join(f"{i+1}. {n['content']}" for i, n in enumerate(all_notes)))
