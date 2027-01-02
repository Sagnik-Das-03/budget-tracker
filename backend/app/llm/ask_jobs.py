"""Ask as a job: the answer is worked out in a thread of its own, so leaving
the page, switching tabs or reloading doesn't stop it. The page follows its
steps (app/llm/ask.py steps) and, coming back, picks it up where it is: the
steps so far are kept until a while after it's done.

In memory only: a job is for the minute or so an answer takes. A job belongs
to the profile it was asked in (db.request_db), and only that profile sees it."""
import contextvars
import logging
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

from fastapi.encoders import jsonable_encoder

from app.core import db
from app.llm import ask as asking

logger = logging.getLogger(__name__)

KEPT_FOR = 10 * 60  # seconds a finished job's steps are kept, for a page coming back to it
WAIT = 15.0  # seconds a reader waits for the next step before saying it's still going


@dataclass
class Job:
    id: str
    profile: Optional[str]
    question: str
    thread_id: Optional[int]
    steps: list[dict[str, Any]] = field(default_factory=list)
    done: bool = False
    finished_at: float = 0.0
    started_at: float = field(default_factory=time.monotonic)
    changed: threading.Condition = field(default_factory=threading.Condition)

    def summary(self) -> dict[str, Any]:
        """`seconds`: how long it has been going, by this computer's clock (a
        page coming back goes on counting from there, whatever its own clock says)."""
        return {"job_id": self.id, "question": self.question, "thread_id": self.thread_id, "done": self.done,
                "seconds": round((self.finished_at or time.monotonic()) - self.started_at, 1)}


_jobs: dict[str, Job] = {}
_lock = threading.Lock()


def start(question: str, thread_id: Optional[int]) -> Job:
    """In this request's context (its profile), in a thread that outlives it.
    Its database session is opened here: no profile, and the request says so."""
    session = db._session_factory()()
    job = Job(secrets.token_hex(8), db.request_db.get(), question, thread_id)
    with _lock:
        _forget_old()
        _jobs[job.id] = job
    context = contextvars.copy_context()
    threading.Thread(target=context.run, args=(_work, job, session), name=f"ask-{job.id}", daemon=True).start()
    return job


def _work(job: Job, session) -> None:
    try:
        for step in asking.steps(session, job.question, job.thread_id, stream=True):
            _add(job, jsonable_encoder(step))
    except Exception as e:
        logger.exception("Ask stopped")
        _add(job, {"step": "done", "answer": f"Something went wrong: {e}", "range": "this_month"})
    finally:
        session.close()
        with job.changed:
            job.done, job.finished_at = True, time.monotonic()
            job.changed.notify_all()


def _add(job: Job, step: dict[str, Any]) -> None:
    with job.changed:
        job.steps.append(step)
        job.changed.notify_all()


def _forget_old() -> None:
    now = time.monotonic()
    for key in [k for k, j in _jobs.items() if j.done and now - j.finished_at > KEPT_FOR]:
        del _jobs[key]


def find(job_id: str) -> Optional[Job]:
    """The job, if it's this profile's."""
    job = _jobs.get(job_id)
    return job if job and job.profile == db.request_db.get() else None


def running() -> list[Job]:
    """This profile's jobs not done yet: what a page coming back picks up."""
    profile = db.request_db.get()
    with _lock:
        return [j for j in _jobs.values() if j.profile == profile and not j.done]


def follow(job: Job, after: int = 0) -> Iterator[dict[str, Any]]:
    """Its steps from the one numbered `after`, as they come, until the last.
    Stopping early (the page went away) leaves the job going."""
    seen = after
    while True:
        with job.changed:
            if seen >= len(job.steps) and not job.done:
                job.changed.wait(WAIT)
            new, finished = job.steps[seen:], job.done
        for step in new:
            seen += 1
            yield {**step, "seq": seen}
        if finished and seen >= len(job.steps):
            return
