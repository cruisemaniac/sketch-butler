"""Speech in and out. Typed input and printed output work everywhere;
local Whisper and the system voice are optional extras.
"""

from __future__ import annotations

import logging
import platform
import queue
import shutil
import subprocess
import threading
from typing import Callable, Iterator, Optional

log = logging.getLogger(__name__)


def make_say(kind: str) -> Callable[[str], None]:
    if kind == "say" or (kind == "auto" and platform.system() == "Darwin" and shutil.which("say")):
        return lambda text: (print(f"Butler: {text}"), subprocess.run(["say", text], check=False))
    if kind == "pyttsx3":
        import pyttsx3  # type: ignore

        engine = pyttsx3.init()
        lock = threading.Lock()

        def speak(text: str) -> None:
            print(f"Butler: {text}")
            with lock:
                engine.say(text)
                engine.runAndWait()

        return speak
    return lambda text: print(f"Butler: {text}")


def typed_lines(prompt: str = "you> ") -> Iterator[str]:
    while True:
        try:
            line = input(prompt)
        except EOFError:
            return
        if line.strip():
            yield line.strip()


def whisper_lines(model_name: str = "base.en", wake_word: Optional[str] = "butler") -> Iterator[str]:
    """Listen on the default mic; yield utterances (after the wake word, or "stop").

    Needs ``pip install faster-whisper sounddevice numpy``. Uses a simple
    energy gate to cut the audio into utterances.
    """
    import numpy as np
    import sounddevice as sd  # type: ignore
    from faster_whisper import WhisperModel  # type: ignore

    model = WhisperModel(model_name, compute_type="int8")
    rate, block = 16000, 1600  # 100 ms blocks
    q: "queue.Queue[np.ndarray]" = queue.Queue()

    def cb(indata, frames, t, status):
        q.put(indata[:, 0].copy())

    with sd.InputStream(samplerate=rate, channels=1, blocksize=block, callback=cb):
        noise = None
        buf, silent = [], 0
        while True:
            chunk = q.get()
            level = float(np.sqrt(np.mean(chunk ** 2)))
            noise = level if noise is None else 0.95 * noise + 0.05 * min(level, noise * 2 + 1e-4)
            speaking = level > max(0.01, 3 * noise)
            if speaking:
                buf.append(chunk)
                silent = 0
            elif buf:
                silent += 1
                buf.append(chunk)
                if silent >= 7:  # 0.7 s of quiet ends an utterance
                    audio = np.concatenate(buf).astype(np.float32)
                    buf, silent = [], 0
                    segs, _ = model.transcribe(audio, language="en", beam_size=1)
                    text = " ".join(s.text for s in segs).strip()
                    if not text:
                        continue
                    low = text.lower()
                    if "stop" in low.split() or wake_word is None:
                        yield text
                    elif wake_word in low:
                        yield text[low.index(wake_word) + len(wake_word):].strip(" ,.!") or "hello"
