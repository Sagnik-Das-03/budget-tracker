"""Ask as a job: leaving the page, switching tabs or reloading doesn't stop
an answer. It goes on in its own thread and is kept; a page coming back picks
it up where it is. Only the profile it was asked in sees it. The model is made up."""
import json
import threading
import time

import anyio
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api import llm
from app.core import db
from app.core.db import Base
from app.imports.demo_data import seed_demo_data
from app.llm import ask as asking
from app.llm import ask_jobs
from app.llm.router import LLMRouter
from app.repositories.chat import ChatRepository
from app.schemas import AskIn

NOTHING = dict(categories=[], exclude_categories=[], transaction_type="ANY", range_type="all_time", range_n=1,
               aggregation="sum", keyword="zomato")


@pytest.fixture
def model(tmp_path, monkeypatch):
    """A made-up model that writes only once let go (gate), in a database of
    the test's own that the job's thread opens its own session on."""
    engine = create_engine(f"sqlite:///{tmp_path / 'ask.db'}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    session = Session()
    seed_demo_data(session)
    session.commit()
    monkeypatch.setattr(LLMRouter, "ready", lambda self, task: True)
    monkeypatch.setattr(db, "_session_factory", lambda: Session)
    monkeypatch.setattr(ask_jobs, "_jobs", {})
    gate = threading.Event()
    monkeypatch.setattr(asking.llm_router, "complete_json", lambda task, prompt, **_: dict(NOTHING))

    def complete_stream(task, prompt, **_):
        gate.wait(10)
        yield "Here it is."
    monkeypatch.setattr(asking.llm_router, "complete_stream", complete_stream)
    gate.session = session
    yield gate
    gate.set()
    session.close()
    engine.dispose()


def wait(job):
    end = time.time() + 10
    while not job.done and time.time() < end:
        time.sleep(0.01)
    assert job.done


def lines(response):
    async def read():
        return [json.loads(line) async for line in response.body_iterator]
    return anyio.run(read)


def test_the_endpoint_names_the_job_then_gives_its_steps(model):
    model.set()
    response = llm.ask_stream(AskIn(question="zomato total"))
    assert response.media_type == "application/x-ndjson"
    got = lines(response)
    assert got[0]["step"] == "job" and got[0]["question"] == "zomato total"
    assert [s["step"] for s in got[1:]] == ["understanding", "understood", "found", "writing", "text", "done"]
    assert [s["seq"] for s in got[1:]] == [1, 2, 3, 4, 5, 6]
    assert isinstance(got[3]["rows"][0]["amount"], float)  # plain JSON


def test_leaving_the_page_does_not_stop_the_answer(model):
    job = ask_jobs.start("zomato total", None)
    reading = ask_jobs.follow(job)
    assert next(reading)["step"] == "understanding"
    reading.close()  # the page went away
    model.set()
    wait(job)
    done = job.steps[-1]
    assert done["step"] == "done", done
    model.session.expire_all()
    [message] = ChatRepository(model.session).list_messages(done["thread_id"])
    assert message.question == "zomato total" and message.answer  # kept all the same


def test_a_page_coming_back_picks_it_up_where_it_is(model):
    job = ask_jobs.start("zomato total", None)
    end = time.time() + 10
    while len(job.steps) < 3 and time.time() < end:  # found, then waiting on the model
        time.sleep(0.01)
    assert [j.id for j in ask_jobs.running()] == [job.id]
    job.started_at -= 20  # as if it had been going a while: a page coming back counts on from there
    assert 20 <= job.summary()["seconds"] < 30
    model.set()
    again = list(ask_jobs.follow(job, after=3))
    assert again[0]["seq"] == 4 and again[-1]["step"] == "done"
    assert ask_jobs.running() == []  # done: nothing left to pick up
    assert ask_jobs.find(job.id) is job  # its steps kept a while, for a page that was away


def test_only_the_profile_it_was_asked_in_sees_it(model):
    model.set()
    job = ask_jobs.start("zomato total", None)
    token = db.request_db.set("someone-else.db")
    try:
        assert ask_jobs.find(job.id) is None and ask_jobs.running() == []
        with pytest.raises(llm.HTTPException):
            llm.ask_job(job.id)
    finally:
        db.request_db.reset(token)
    wait(job)


def test_a_failure_ends_it_with_a_done_step(model, monkeypatch):
    def broken(*_, **__):
        raise RuntimeError("disk full")
    monkeypatch.setattr(asking, "steps", broken)
    job = ask_jobs.start("zomato total", None)
    wait(job)
    assert job.steps[-1]["step"] == "done" and "disk full" in job.steps[-1]["answer"]


def test_finished_jobs_are_forgotten_after_a_while(model, monkeypatch):
    model.set()
    job = ask_jobs.start("zomato total", None)
    wait(job)
    monkeypatch.setattr(ask_jobs, "KEPT_FOR", 0)
    ask_jobs.start("zomato total", None)
    assert ask_jobs.find(job.id) is None
