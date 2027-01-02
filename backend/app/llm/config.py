from pathlib import Path

from app.core.config import settings

# The AI's tasks. Which model does each is only what the admin sets on the
# Admin page (models_store.py): there is no built-in list of models and no
# suggestion. A task with no model set has its features off.
TASKS = ("autocomplete", "categorize", "query_parse", "search", "quick_add", "summarize", "explain", "train")

# A task with no model of its own uses another's, until one is chosen: each
# feature can have its own (training runs in the background, so it can have a
# bigger, slower one), and a copy set up before they were apart keeps working.
SAME_AS = {"train": "query_parse", "search": "query_parse", "quick_add": "query_parse", "explain": "summarize"}

# Where a model runs: the processor, or the graphics chip (a build for web browsers
# or graphics chips runs only there). Each model's own choice, else LLM_BACKEND.
WHERE = ("cpu", "gpu")

# Tasks whose model gets loaded eagerly at startup (see LLMRouter.warm_up) -
# everything else loads lazily on first use, so a big model set for chat or
# the recap isn't loaded on every start just in case.
EAGER_TASKS = {"autocomplete", "categorize"}


class ModelCantLoad(RuntimeError):
    """The model set for a task can't be started on this computer (its file was
    made for something else, a web browser say): the words say so, for the screen."""

    def __init__(self, model_key: str, backend: str, cause: Exception):
        self.model_key, self.backend, self.cause = model_key, backend, cause
        where = "graphics chip (GPU)" if backend == "gpu" else "processor (CPU)"
        super().__init__(
            f"The model {model_key} can't be started on this computer's {where}: a build for web browsers, "
            "for one, runs only on a graphics chip. Choose another model on the Admin page.")


# An OpenVINO model is a folder: this file, and what it needs beside it.
OPENVINO_FILE = "openvino_model.xml"
OPENVINO_NEEDED = ("openvino_model.bin", "openvino_tokenizer.xml", "openvino_detokenizer.xml")


def is_openvino_model(folder: Path) -> bool:
    return all((folder / name).is_file() for name in (OPENVINO_FILE, *OPENVINO_NEEDED))


def model_path(model_key: str) -> Path:
    """A model's file in its own folder under the models folder (models_store.py
    puts it there): the one .litertlm (each model's caches, named after it, are
    written beside it), or a whole OpenVINO model's openvino_model.xml. A path
    that doesn't exist when it's gone."""
    folder = settings.lite_llm_dir / model_key
    found = sorted(folder.glob("*.litertlm")) if folder.is_dir() else []
    if found:
        return found[0]
    return folder / OPENVINO_FILE if is_openvino_model(folder) else folder / f"{model_key}.litertlm"


def engine_of(path: Path) -> str:
    """Which runtime a model's file is for: "openvino" or "litert"."""
    return "openvino" if path.name == OPENVINO_FILE else "litert"
