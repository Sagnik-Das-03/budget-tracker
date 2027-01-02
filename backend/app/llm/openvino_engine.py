"""OpenVINO, the second way a model runs: a folder made for it (openvino_model.xml
and its tokenizer) instead of a .litertlm file. Much faster on an Intel laptop's
processor. Given the shape of a LiteRT-LM engine (create_conversation,
send_message, send_message_stream, close), so the router drives both alike.

Windows only (requirements.txt): the phone and the Linux builds don't have it,
and a model made for it then says so on the Admin page."""
import importlib.util
import json
import logging
import os
import queue
import threading
from pathlib import Path
from typing import Any, Iterator, Optional

# OpenVINO's usage reports are only ever sent by its model-conversion tools, which
# the app doesn't use; this says no for the rest too.
os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")

# Loaded on first use only (_load): it brings numpy, a second or so, and on
# Windows numpy's start hangs while another thread waits on input (the
# simulated phone's screen does). Whether it's here is known without loading it.
openvino_genai: Any = None
_FOUND = importlib.util.find_spec("openvino_genai") is not None
logger = logging.getLogger(__name__)


def here() -> bool:
    """OpenVINO is installed (the Windows app), so its models can run."""
    return openvino_genai is not None or _FOUND


def _load():
    global openvino_genai
    if openvino_genai is None:
        import openvino_genai as loaded  # pyright: ignore[reportMissingImports] - Windows only
        openvino_genai = loaded
    return openvino_genai

def _piece(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}]}


def _can_guide(pipe) -> bool:
    """Whether answers can be guided to a JSON shape: that needs the
    tokenizer's word list, which some community uploads leave out. Tried
    without it, OpenVINO fails, and that model then fails every question
    after it: so it's found out here, before any."""
    try:
        return len(pipe.get_tokenizer().get_vocab()) > 0
    except Exception:  # quiet: OpenVINO raises when the word list is empty; the caller logs it
        return False


class OpenVinoEngine:
    """One model, loaded once (a few seconds) and kept."""

    def __init__(self, folder: Path, backend: str):
        self.pipe = _load().LLMPipeline(str(folder), "GPU" if backend == "gpu" else "CPU")
        self.guided = _can_guide(self.pipe)
        if not self.guided:
            logger.warning("This OpenVINO model's tokenizer has no word list: its JSON answers are asked for in words")

    def create_conversation(self, *, system_message: Optional[str] = None, max_output_tokens: int = 64,
                            **_) -> "_Conversation":
        """Thinking is turned off by the router's /no_think, as for LiteRT-LM."""
        return _Conversation(self, system_message, max_output_tokens)

    def close(self) -> None:
        self.pipe = None


class _Conversation:
    """One question and its answer."""

    def __init__(self, engine: OpenVinoEngine, system_message: Optional[str], max_output_tokens: int):
        self.engine, self.system_message, self.max_output_tokens = engine, system_message, max_output_tokens

    @property
    def pipe(self):
        return self.engine.pipe

    def _asked(self, prompt: str, json_schema: Optional[dict] = None):
        genai = _load()
        messages = [{"role": "system", "content": self.system_message}] if self.system_message else []
        config = genai.GenerationConfig(max_new_tokens=self.max_output_tokens)
        if json_schema is not None:  # grammar-guided, as LiteRT-LM's constrained decoding
            config.structured_output_config = genai.StructuredOutputConfig(json_schema=json.dumps(json_schema))
        return genai.ChatHistory([*messages, {"role": "user", "content": prompt}]), config

    def send_message(self, prompt: str, response_format: Optional[dict] = None) -> dict[str, Any]:
        """response_format: the JSON schema the answer must follow, if any.
        A model whose tokenizer can't guide to it is asked with the shape in
        words instead (the router reads and mends the JSON it writes)."""
        if response_format is not None and not self.engine.guided:
            prompt += f"\n\nAnswer with only a JSON object following this JSON schema:\n{json.dumps(response_format)}"
            response_format = None
        return _piece(str(self.pipe.generate(*self._asked(prompt, response_format))))

    def send_message_stream(self, prompt: str) -> Iterator[dict[str, Any]]:
        """The words as the model writes them. Stopped early (the reader went
        away), the model stops too, before the next question can start."""
        history, config = self._asked(prompt)
        pieces: queue.Queue = queue.Queue()
        stop = threading.Event()

        def wrote(text: str) -> bool:
            pieces.put(text)
            return stop.is_set()  # True: stop writing

        def run() -> None:
            try:
                self.pipe.generate(history, config, wrote)
            except Exception as e:  # quiet: handed to the reader, which raises it again
                pieces.put(e)
            finally:
                pieces.put(None)

        worker = threading.Thread(target=run, name="openvino-stream", daemon=True)
        worker.start()
        try:
            while (item := pieces.get()) is not None:
                if isinstance(item, Exception):
                    raise item
                yield _piece(item)
        finally:
            stop.set()
            worker.join()

    def close(self) -> None:
        pass
