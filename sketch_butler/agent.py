"""The voice agent: Claude picks a skill from what you say, the Butler does it.

Claude only ever chooses among a few tools; every tool call goes through
the Butler and its safety layer, so a bad plan from the model cannot move
the arm anywhere the code would not. While a skill runs, the listener
keeps going and the word "stop" halts the arm at once, without waiting
for the model.

The loop is the plain Messages API tool-use loop (not a hosted agent),
because the tools drive hardware on this machine and the stop path has to
stay local.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
from typing import Any, Callable, Dict, List, Optional

from .butler import Butler
from .safety import EmergencyStop, UnsafeTarget

log = logging.getLogger(__name__)

SYSTEM = """You are Sketch Butler, a small robot arm on a desk. You talk to people \
through a speaker, so keep every reply to one or two short, warm, slightly cheeky \
spoken sentences, with no lists or formatting.

You can draw a portrait of the person in front of you (stipple dots by default, \
which looks retro), draw anything they name ("draw a cat") from your own imagination, \
draw test patterns, fetch small desk objects and hand them over, \
go home, and stop. Call a tool whenever the person asks for one of those; for \
anything else, just talk. Before a portrait, say something playful like asking \
them to hold still. While drawing, you get progress notes; you may comment on them \
briefly. If a tool reports a problem (no paper found, can't reach, can't see the \
object), say plainly what the person can do about it. Never invent results."""

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "draw_portrait",
        "description": "Take a photo of the person with the front camera and draw it on the paper. "
        "Finds the paper on the table by itself. Takes several minutes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "style": {
                    "type": "string",
                    "enum": ["stipple", "dotted", "lines"],
                    "description": "stipple = shaded dots (default, retro look); dotted = outlines made of dots; lines = continuous pen lines.",
                }
            },
            "required": ["style"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "draw_subject",
        "description": "Draw something the person names (an animal, object, scene, doodle) as your own "
        "line drawing on the paper. Not for portraits of the person in front of you.",
        "input_schema": {
            "type": "object",
            "properties": {
                "subject": {"type": "string", "description": "What to draw, in a few words, e.g. 'a cat wearing a hat'."},
                "style": {
                    "type": "string",
                    "enum": ["dotted", "lines"],
                    "description": "dotted = lines made of dots (default, retro look); lines = continuous pen lines.",
                },
            },
            "required": ["subject", "style"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "draw_pattern",
        "description": "Draw a test pattern on the paper (for checking the arm).",
        "input_schema": {
            "type": "object",
            "properties": {"pattern": {"type": "string", "enum": ["square", "circle", "spiral", "grid"]}},
            "required": ["pattern"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "fetch",
        "description": "Find a named object on the table with the overhead camera, pick it up, and put it in the person's open palm (or the tray if no hand shows up).",
        "input_schema": {
            "type": "object",
            "properties": {"item": {"type": "string", "description": "Short name, e.g. 'scissors', 'blue highlighter'."}},
            "required": ["item"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "go_home",
        "description": "Move the arm back to its resting pose. Also clears a stop.",
        "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        "strict": True,
    },
]


class Agent:
    def __init__(
        self,
        butler: Butler,
        say: Callable[[str], None],
        client=None,
    ):
        import anthropic

        self.butler = butler
        self.cfg = butler.cfg.agent
        self.say = say
        self.client = client or anthropic.Anthropic()
        self.messages: List[Dict[str, Any]] = []
        self.heard: "queue.Queue[str]" = queue.Queue()

    # ----------------------------------------------------------- tools
    def _run_tool(self, name: str, args: Dict[str, Any]) -> str:
        b = self.butler
        notes: List[str] = []

        def progress(msg: str) -> None:
            notes.append(msg)
            log.info(msg)

        if name == "draw_portrait":
            self.say("Hold still, this is my good side too.")
            return b.sketch(style=args.get("style", "stipple"), progress=progress)
        if name == "draw_subject":
            return b.sketch(subject=args["subject"], style=args.get("style", "dotted"), progress=progress)
        if name == "draw_pattern":
            return b.sketch(pattern=args["pattern"], progress=progress)
        if name == "fetch":
            return b.fetch(args["item"], progress=progress)
        if name == "go_home":
            return b.home()
        raise ValueError(f"unknown tool {name}")

    def execute(self, name: str, args: Dict[str, Any]) -> tuple[str, bool]:
        """Run a tool in a worker thread; a heard "stop" halts it at once."""
        result: Dict[str, Any] = {}

        def work():
            try:
                with self.butler.lock:
                    result["text"] = self._run_tool(name, args)
            except EmergencyStop:
                result["text"], result["error"] = "Stopped by the person. The arm is holding still.", True
            except (UnsafeTarget, LookupError, ValueError, RuntimeError) as exc:
                result["text"], result["error"] = f"Problem: {exc}", True
            except Exception as exc:  # keep the agent alive, but report it
                log.exception("tool %s failed", name)
                result["text"], result["error"] = f"Unexpected error: {exc}", True

        t = threading.Thread(target=work, daemon=True)
        t.start()
        while t.is_alive():
            try:
                heard = self.heard.get(timeout=0.1)
            except queue.Empty:
                continue
            if is_stop(heard):
                self.butler.stop()
        return result.get("text", ""), bool(result.get("error"))

    # ------------------------------------------------------------ turn
    def respond(self, text: str) -> str:
        """One user utterance in, the spoken reply out (tools run in between)."""
        if is_stop(text):
            self.butler.stop()
            self.say("Stopping.")
            return "Stopping."
        self.messages.append({"role": "user", "content": text})
        spoken = []
        while True:
            response = self.client.beta.messages.create(
                model=self.cfg.model,
                max_tokens=2000,
                system=SYSTEM,
                tools=TOOLS,
                messages=self.messages,
                output_config={"effort": self.cfg.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            if response.stop_reason == "refusal":
                self.messages.pop()
                msg = "Sorry, I can't help with that one."
                self.say(msg)
                return msg
            self.messages.append({"role": "assistant", "content": response.content})
            for block in response.content:
                if block.type == "text" and block.text.strip():
                    spoken.append(block.text.strip())
                    self.say(block.text.strip())
            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason != "tool_use":
                break
            results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                args = block.input if isinstance(block.input, dict) else json.loads(block.input)
                log.info("tool %s %s", block.name, args)
                text_out, is_error = self.execute(block.name, args)
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": text_out, "is_error": is_error}
                )
            self.messages.append({"role": "user", "content": results})
        return " ".join(spoken)


def is_stop(text: str) -> bool:
    words = text.lower().replace(",", " ").replace(".", " ").replace("!", " ").split()
    return any(w in ("stop", "freeze", "halt") for w in words)
