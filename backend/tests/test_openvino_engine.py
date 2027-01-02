"""OpenVINO, the second way a model runs: a folder of files instead of a
.litertlm file, downloaded from its Hugging Face page, and driven by the router
like a LiteRT-LM model. OpenVINO itself is made up here (it's Windows only)."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from app.llm import config, models_store, openvino_engine, router as router_module
from app.llm.router import LLMRouter

FILES = {"openvino_model.xml": b"<net/>", "openvino_model.bin": b"w" * 5000, "openvino_tokenizer.xml": b"<t/>",
         "openvino_tokenizer.bin": b"t", "openvino_detokenizer.xml": b"<d/>", "openvino_detokenizer.bin": b"d",
         "config.json": b"{}", "README.md": b"not needed"}


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(config.settings, "lite_llm_models_dir", str(tmp_path / "models"))
    monkeypatch.setattr(models_store, "CHOICES", tmp_path / "ai_tasks.json")
    monkeypatch.setattr(models_store, "_busy", {})
    return tmp_path / "models"


def put(store, key="some_model_ov", files=FILES, name="Some-Model-ov"):
    folder = store / key
    folder.mkdir(parents=True)
    for file_name, data in files.items():
        (folder / file_name).write_bytes(data)
    (folder / models_store.NAME).write_text(name, encoding="utf-8")
    return key


class Pipeline:
    """OpenVINO's LLMPipeline, made up: says what it was asked."""
    asked: list = []

    def __init__(self, folder, device):
        self.folder, self.device = folder, device

    def get_tokenizer(self):
        return SimpleNamespace(get_vocab=lambda: {"petrol": 1, "rent": 2})

    def generate(self, history, config, streamer=None):
        Pipeline.asked.append((history, config))
        if streamer is None:
            return json.dumps({"category": "Fuel"}) if config.structured_output_config else "You spent Rs 500."
        for piece in ["<think>\n\n", "</think>\n\n", "You spent ", "Rs 500."]:
            if streamer(piece):
                break


@pytest.fixture
def openvino(monkeypatch):
    Pipeline.asked = []
    fake = SimpleNamespace(
        LLMPipeline=Pipeline, ChatHistory=lambda messages: messages,
        GenerationConfig=lambda max_new_tokens: SimpleNamespace(max_new_tokens=max_new_tokens, structured_output_config=None),
        StructuredOutputConfig=lambda json_schema: json.loads(json_schema))
    monkeypatch.setattr(openvino_engine, "openvino_genai", fake)
    return fake


def test_a_folder_is_a_model_only_when_whole(store):
    key = put(store)
    assert config.engine_of(config.model_path(key)) == "openvino"
    (store / key / "openvino_detokenizer.xml").unlink()
    assert key not in models_store.added_keys()


def test_it_is_listed_with_its_name_size_and_engine(store):
    key = put(store)
    [model] = models_store.listing()
    assert (model["key"], model["name"], model["engine"]) == (key, "Some-Model-ov", "openvino")
    assert model["size"] == sum(len(d) for d in FILES.values()) + len("Some-Model-ov")
    assert models_store.display_name(key) == "Some-Model-ov"


def test_the_router_runs_it_with_openvino(store, openvino):
    key = put(store)
    models_store.choose("query_parse", key)
    r = LLMRouter()
    assert r.ready("query_parse")
    schema = {"type": "object", "properties": {"category": {"type": "string"}}}
    assert r.complete_json("query_parse", "petrol last month?", schema=schema, system_message="Read it.") == {"category": "Fuel"}
    history, cfg = Pipeline.asked[-1]
    assert history == [{"role": "system", "content": "Read it.\n/no_think"}, {"role": "user", "content": "petrol last month?"}]
    assert cfg.structured_output_config == schema and cfg.max_new_tokens == 150
    assert r._engines[key].pipe.device == "CPU"
    assert "".join(r.complete_stream("query_parse", "how much?")) == "You spent Rs 500."  # no think block
    assert r.complete("query_parse", "how much?") == "You spent Rs 500."


def test_its_graphics_chip_setting_is_used(store, openvino):
    key = put(store)
    models_store.choose("query_parse", key)
    models_store.set_runs_on(key, "gpu")
    r = LLMRouter()
    r.complete("query_parse", "q")
    assert r._engines[key].pipe.device == "GPU"


def test_without_openvino_it_says_so_and_stays_off(store, monkeypatch):
    monkeypatch.setattr(openvino_engine, "openvino_genai", None)
    monkeypatch.setattr(openvino_engine, "_FOUND", False)
    monkeypatch.setattr(router_module, "litert_lm", object())  # LiteRT-LM is here
    key = put(store)
    models_store.choose("query_parse", key)
    r = LLMRouter()
    assert not r.ready("query_parse")
    assert "needs OpenVINO" in r.reason("query_parse")
    assert r.check_loads(key) is None  # nothing to try


def test_a_stream_left_early_stops_the_model(store, openvino):
    """The reader goes away after the first words: the model stops before the
    next question can take its turn."""
    key = put(store)
    engine = openvino_engine.OpenVinoEngine(store / key, "cpu")
    pieces = engine.create_conversation(system_message=None, max_output_tokens=8).send_message_stream("q")
    next(pieces)
    pieces.close()  # joins the writer: nothing left running


@pytest.fixture
def hugging_face():
    files = dict(FILES)

    class Site(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/api/models/Someone/Some-Model-ov/tree/main":
                body = json.dumps([{"type": "file", "path": n, "size": len(d)} for n, d in files.items()]
                                  + [{"type": "directory", "path": "extra"}]).encode()
            elif self.path.startswith("/Someone/Some-Model-ov/resolve/main/"):
                body = files[self.path.rsplit("/", 1)[1]]
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}/Someone/Some-Model-ov", files=files)
    server.shutdown()
    server.server_close()


def wait_done():
    end = time.time() + 20  # slow when the whole suite runs at once
    while any(b.get("how") for b in models_store._busy.values()) and time.time() < end:
        time.sleep(0.01)


def test_a_model_downloads_from_its_hugging_face_page(store, hugging_face):
    models_store.download(hugging_face.url)
    wait_done()
    [model] = models_store.listing()
    assert (model["key"], model["name"], model["engine"], model["here"]) == ("some_model_ov", "Some-Model-ov", "openvino", True)
    got = sorted(p.name for p in (store / "some_model_ov").iterdir())
    assert "README.md" not in got and "openvino_model.bin" in got  # only the model's own files
    assert not (store / "some_model_ov.part").exists()


def test_a_page_that_isnt_an_openvino_model_is_refused(store, hugging_face):
    del hugging_face.files["openvino_model.xml"]
    with pytest.raises(models_store.ModelError, match="isn't an OpenVINO model"):
        models_store.download(hugging_face.url)
    assert models_store.listing() == []


def test_a_download_cut_short_leaves_nothing(store, hugging_face, monkeypatch):
    real = models_store.urllib.request.urlopen

    def failing(request, timeout):
        if "openvino_tokenizer" in request.full_url:
            raise OSError("the network went away")
        return real(request, timeout=timeout)
    monkeypatch.setattr(models_store.urllib.request, "urlopen", failing)
    models_store.download(hugging_face.url)
    wait_done()
    assert models_store.added_keys() == [] and not (store / "some_model_ov.part").exists()
    assert "download stopped" in models_store.listing()[0]["error"]


@pytest.mark.parametrize("url", [
    "https://huggingface.co/Someone",  # no model named
    "https://huggingface.co/a/b/blob/main/m.xml",  # a file's page
    "https://example.com/a/b",
])
def test_only_a_hugging_face_model_page_is_taken(store, url):
    with pytest.raises(models_store.ModelError):
        models_store.download(url)


class NoVocabulary(Pipeline):
    """A community upload whose tokenizer leaves out its word list: guided to
    a JSON shape it fails, and then fails every question after (as the real one)."""
    broken = False

    def get_tokenizer(self):
        def empty():
            raise RuntimeError("Tokenizer vocab is empty.")
        return SimpleNamespace(get_vocab=empty)

    def generate(self, history, config, streamer=None):
        if config.structured_output_config or NoVocabulary.broken:
            NoVocabulary.broken = True
            raise RuntimeError("Structured output requires the tokenizer to expose its full vocabulary")
        Pipeline.asked.append((history, config))
        return '```json\n{"category": "Fuel"}\n```'


def test_a_model_that_cant_be_guided_to_json_is_asked_in_words(store, openvino):
    openvino.LLMPipeline, NoVocabulary.broken = NoVocabulary, False
    key = put(store)
    models_store.choose("query_parse", key)
    r = LLMRouter()
    schema = {"type": "object", "properties": {"category": {"type": "string"}}}
    for _ in range(2):
        assert r.complete_json("query_parse", "petrol last month?", schema=schema) == {"category": "Fuel"}
    assert not NoVocabulary.broken  # found out when it loaded: never guided
    history, cfg = Pipeline.asked[-1]
    assert cfg.structured_output_config is None and json.dumps(schema) in history[-1]["content"]
    assert r.complete("query_parse", "how much?").startswith("```json")  # and plain questions still work


@pytest.mark.parametrize("written, read", [
    ('```json\n{"category": "Fuel"}\n```', {"category": "Fuel"}),
    ('Sure! {"category": "Fuel"} is it.', {"category": "Fuel"}),
    ('"category": "Fuel"', {"category": "Fuel"}),  # its field without the braces
])
def test_json_written_without_a_grammar_is_read(written, read, monkeypatch):
    r = LLMRouter()
    monkeypatch.setattr(r, "_raw_complete", lambda *a, **k: written)
    assert r.complete_json("query_parse", "q", schema={"type": "object"}) == read


def test_an_answer_that_isnt_an_object_says_so(monkeypatch):
    r = LLMRouter()
    monkeypatch.setattr(r, "_raw_complete", lambda *a, **k: '"category"')
    with pytest.raises(ValueError, match="shape asked for"):
        r.complete_json("query_parse", "q", schema={"type": "object"})
