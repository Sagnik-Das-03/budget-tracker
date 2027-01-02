"""The transaction routes' refusals, through FastAPI: deleting for good keeps
this computer and Google Sheets agreeing (a row still in the Sheet would
come back with the next sync), and a missing row is a 404, never a 500."""
from datetime import datetime

import pytest

from app.api import transactions as tx_api
from app.core import db
from app.models import SyncStatus, Transaction, TransactionType
from app.repositories.transactions import TransactionRepository
from app.sync import scheduler
from tests.test_api_wiring import PROFILE, call, home  # noqa: F401  (fixture)

ROW = {"date": "2026-12-20", "description": "Chai", "amount": 20, "transaction_type": "Expense", "category": "Food-Order"}


def api(method, path, body=None):
    return call(tx_api.router, method, f"/api/transactions{path}", body)


def _new(**row) -> str:
    status, body = api("POST", "", {**ROW, **row})
    assert status == 200
    return body["transaction_id"]


def _mark(tid: str, *, synced: bool, status: SyncStatus):
    """As if a sync had sent it to the Sheet (`synced`), then left it in `status`."""
    with db.session_for(f"{PROFILE}.db") as s:
        txn = TransactionRepository(s).get_by_transaction_id(tid)
        txn.last_synced_at = datetime(2026, 12, 21) if synced else None
        txn.sync_status = status
        s.commit()


def _exists(tid: str) -> bool:
    with db.session_for(f"{PROFILE}.db") as s:
        return TransactionRepository(s).get_by_transaction_id(tid) is not None


@pytest.fixture()
def sheet(monkeypatch):
    """A Sheet that is set up: what was cleared from it, and whether clearing fails."""
    state = {"cleared": [], "fail": False}
    monkeypatch.setattr(scheduler, "_sheets_client", lambda: object())
    monkeypatch.setattr(scheduler, "get_spreadsheet_id", lambda: "sheet-1")

    def clear(_sheets, _sid, ids):
        if state["fail"]:
            raise RuntimeError("quota exceeded")
        state["cleared"].extend(sorted(ids))
    monkeypatch.setattr(tx_api, "clear_sheet_rows", clear)
    return state


def test_only_a_row_in_the_trash_can_be_deleted_for_good(home):  # noqa: F811
    tid = _new()
    assert api("DELETE", f"/{tid}/permanent") == (400, {"detail": "Transaction is not in trash - delete it first"})
    assert api("DELETE", "/TXN-NOPE/permanent")[0] == 404
    assert api("DELETE", f"/{tid}") == (200, {"ok": True})
    assert api("DELETE", f"/{tid}/permanent") == (200, {"ok": True})  # never synced: nothing in a Sheet
    assert not _exists(tid)


def test_a_deletion_not_synced_yet_waits(home, sheet):  # noqa: F811
    tid = _new()
    api("DELETE", f"/{tid}")
    _mark(tid, synced=True, status=SyncStatus.pending)
    status, body = api("DELETE", f"/{tid}/permanent")
    assert status == 409 and "hasn't synced" in body["detail"]
    assert _exists(tid) and sheet["cleared"] == []


def test_a_synced_row_goes_from_the_sheet_first_or_stays(home, sheet):  # noqa: F811
    tid = _new()
    api("DELETE", f"/{tid}")
    _mark(tid, synced=True, status=SyncStatus.synced)
    sheet["fail"] = True
    status, body = api("DELETE", f"/{tid}/permanent")
    assert status == 503 and "NOT deleted locally" in body["detail"]
    assert _exists(tid)
    sheet["fail"] = False
    assert api("DELETE", f"/{tid}/permanent") == (200, {"ok": True})
    assert sheet["cleared"] == [tid] and not _exists(tid)


def test_many_at_once_skip_the_synced_ones_when_the_sheet_fails(home, sheet):  # noqa: F811
    synced, local = _new(description="Synced"), _new(description="Local")
    api("POST", "/bulk_delete", {"transaction_ids": [synced, local]})
    _mark(synced, synced=True, status=SyncStatus.synced)
    sheet["fail"] = True
    status, body = api("POST", "/bulk_permanent_delete", {"transaction_ids": [synced, local]})
    assert status == 200 and body["deleted"] == 1 and body["blocked"] == 1
    assert _exists(synced) and not _exists(local)


def test_a_missing_row_is_a_404_for_every_change(home):  # noqa: F811
    assert api("PUT", "/TXN-NOPE", ROW) == (404, {"detail": "Transaction not found"})
    assert api("DELETE", "/TXN-NOPE") == (404, {"detail": "Transaction not found"})
    assert api("POST", "/TXN-NOPE/restore") == (404, {"detail": "Transaction not found in trash"})


def test_a_deleted_row_comes_back_from_the_trash(home):  # noqa: F811
    tid = _new()
    api("DELETE", f"/{tid}")
    assert [t["transaction_id"] for t in api("GET", "/trash")[1]] == [tid]
    status, body = api("POST", f"/{tid}/restore")
    assert status == 200 and body["description"] == "Chai"
    assert api("GET", "/trash")[1] == []


def test_a_split_that_does_not_add_up_is_refused_with_its_reason(home):  # noqa: F811
    tid = _new(amount=100)
    status, body = api("POST", f"/{tid}/split", {"parts": [{"category": "Food-Order", "amount": 60}, {"category": "Shopping", "amount": 30}]})
    assert (status, body) == (400, {"detail": "The parts add up to 90.00, not 100.00."})
    assert api("POST", "/TXN-NOPE/unsplit") == (404, {"detail": "This isn't part of a split."})


def test_a_row_in_the_income_category_is_always_income(home):  # noqa: F811
    """An expense there would count as spending while reading as income (a
    "PF Installment" under Income, counted in Expenses). Added, added together
    or changed: the type becomes Income, nothing is refused."""
    def kind(tid):
        with db.session_for(f"{PROFILE}.db") as s:
            return TransactionRepository(s).get_by_transaction_id(tid).transaction_type.value
    status, body = api("POST", "", {**ROW, "category": "Income"})
    assert status == 200 and kind(body["transaction_id"]) == "Income"
    status, body = api("POST", "/bulk", {"transactions": [ROW, {**ROW, "category": "Income"}]})
    assert status == 200 and [kind(t["transaction_id"]) for t in body] == ["Expense", "Income"]
    tid = _new()
    assert api("PUT", f"/{tid}", {**ROW, "category": "Income"})[0] == 200 and kind(tid) == "Income"
    assert api("PUT", f"/{tid}", {**ROW, "category": "Income", "transaction_type": "Expense"})[0] == 200
    assert kind(tid) == "Income"  # still: the category says so
    assert kind(_new(category="Food-Order", transaction_type="Income")) == "Income"  # a refund: fine
    assert kind(_new(category="Food-Order")) == "Expense"


def _count() -> int:
    with db.session_for(f"{PROFILE}.db") as s:
        return s.query(Transaction).filter(Transaction.deleted_at.is_(None)).count()


def test_a_row_put_back_from_a_saved_copy_stays_as_it_was(home):  # noqa: F811
    """A restore or the Sheet's copy in a conflict: what was there before the check keeps coming back."""
    from app.repositories.accounts import AccountRepository
    from app.repositories.categories import CategoryRepository
    with db.session_for(f"{PROFILE}.db") as s:
        income, account = CategoryRepository(s).add("Income"), AccountRepository(s).resolve(None)
        kept = dict(date=datetime(2026, 12, 20).date(), description="Old", amount=5, transaction_type="Expense",
                    category=income, account=account)
        assert TransactionRepository(s).create(**kept).transaction_type.value == "Income"
        assert TransactionType(TransactionRepository(s).create(**kept, as_it_was=True).transaction_type) == TransactionType.expense
