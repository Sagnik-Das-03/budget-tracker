"""Logging in as admin is not a way into an account's profiles: it ends the
account login it came with, so they take that account's password again.
Another tab logged into its own account stays in it."""
from app.security import one_login
from app.security.user_registry import registry
from tests.test_share_on_wifi import HERE, PHONE, Device, shared  # noqa: F401  (the fixture)


def _tab(cookies=None):
    """A tab of this computer's browser: tabs share the cookies, each keeps its own account login."""
    tab = Device(HERE)
    if cookies is not None:
        tab.cookies = cookies
    return tab


def _log_in(tab, account, password):
    status, body = tab.call("POST", "/api/account/login", {"username": account, "password": password})
    assert status == 200
    tab.headers[one_login.ACCOUNT_HEADER] = body["tab_token"]


def test_admin_ends_the_account_login_it_came_with(shared):
    registry.set_password("admin", "admin-pw")
    tab = _tab()
    _log_in(tab, "Asha", "asha-pw")
    assert tab.open("Asha-SBI") == 200
    assert tab.open("admin", "admin-pw") == 200
    assert one_login.ACCOUNT_COOKIE not in tab.cookies
    assert tab.open("Asha-SBI") == 403  # its own token, still sent, no longer counts
    tab.headers.clear()
    assert tab.open("Asha-SBI") == 403
    _log_in(tab, "Asha", "asha-pw")  # the account's password again: fine
    assert tab.open("Asha-SBI") == 200


def test_another_tab_in_its_own_account_stays(shared):
    registry.set_password("admin", "admin-pw")
    first = _tab()
    other = _tab(first.cookies)  # same browser
    _log_in(other, "Ravi", "ravi-pw")
    _log_in(first, "Asha", "asha-pw")
    assert first.open("admin", "admin-pw") == 200
    assert other.open("Ravi") == 200


def test_on_another_device_the_login_ends_too(shared):
    registry.set_password("admin", "admin-pw")
    phone = Device(PHONE)
    assert phone.login("Asha", "asha-pw") == 200
    kept = dict(phone.cookies)
    assert phone.open("admin", "admin-pw") == 200
    phone.cookies = {**phone.cookies, **{k: v for k, v in kept.items() if k == one_login.ACCOUNT_COOKIE}}  # a copy kept
    assert phone.open("Asha-SBI") == 403
