"""Who is allowed to use the app.

On a laptop the app needs no sign-in: it only answers on 127.0.0.1, so whoever
is at the keyboard is already the owner. On a server that anyone can reach, that
is not true any more, so the server is started with --auth FILE and everything
behind it needs a sign-in.

The password itself is never written down. The file keeps a scrypt hash of it
and a secret used to sign session cookies. A session is the signed cookie and
nothing else, so there is no session table to grow and a restart does not sign
everybody out.

To make the file and set a password:

    python -m mashpath.webapp.auth auth.json mashai
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path

N, R, P, DKLEN = 1 << 15, 8, 1, 32     # scrypt, about 0.1 s per try on a small VPS
MAXMEM = 64 << 20
SESSION_DAYS = 7


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _derive(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=N, r=R, p=P, dklen=DKLEN, maxmem=MAXMEM)


def load(path) -> dict:
    """Read the file. Raises FileNotFoundError if it is not there yet."""
    cfg = json.loads(Path(path).read_text())
    if not isinstance(cfg.get("users"), dict) or not cfg.get("secret"):
        raise ValueError(f"{path} is not a sign-in file.")
    return cfg


def save(path, cfg) -> None:
    p = Path(path)
    tmp = p.with_suffix(p.suffix + ".new")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    os.chmod(tmp, 0o600)                   # the hash and the signing secret are in here
    tmp.replace(p)


def set_password(path, user: str, password: str) -> None:
    """Add or change one user's password, making the file if it is not there."""
    if len(password) < 12:
        raise ValueError("Use at least 12 characters.")
    try:
        cfg = load(path)
    except FileNotFoundError:
        cfg = {"secret": _b64(secrets.token_bytes(32)), "users": {}}
    salt = secrets.token_bytes(16)
    cfg["users"][user] = {"salt": _b64(salt), "hash": _b64(_derive(password, salt))}
    save(path, cfg)


def check(cfg: dict, user: str, password: str) -> bool:
    """True if this is the right password. Takes the same time when the user does not exist."""
    u = cfg["users"].get(user) or {"salt": _b64(b"\0" * 16), "hash": _b64(b"\0" * DKLEN)}
    got = _derive(password, _unb64(u["salt"]))
    ok = hmac.compare_digest(got, _unb64(u["hash"]))
    return ok and user in cfg["users"]


def issue(cfg: dict, user: str, days: int = SESSION_DAYS) -> str:
    """A cookie value that says who this is and when it stops counting."""
    body = f"{_b64(user.encode())}.{int(time.time()) + days * 86400}"
    sig = hmac.new(_unb64(cfg["secret"]), body.encode(), hashlib.sha256).digest()
    return f"{body}.{_b64(sig)}"


def verify(cfg: dict, token: str | None) -> str | None:
    """The user the cookie is for, or None if it is missing, altered or out of date."""
    if not token or token.count(".") != 2:
        return None
    name, until, sig = token.split(".")
    body = f"{name}.{until}"
    want = hmac.new(_unb64(cfg["secret"]), body.encode(), hashlib.sha256).digest()
    try:
        if not hmac.compare_digest(want, _unb64(sig)) or int(until) < time.time():
            return None
        user = _unb64(name).decode()
    except (ValueError, UnicodeDecodeError):
        return None
    return user if user in cfg["users"] else None


def main(argv=None) -> int:
    import argparse
    import getpass
    p = argparse.ArgumentParser(description="Set the password for the web app's sign-in file.")
    p.add_argument("file", help="where the sign-in file goes, e.g. /srv/mashai/auth.json")
    p.add_argument("user", help="the user name to set a password for")
    a = p.parse_args(argv)
    pw = getpass.getpass(f"New password for {a.user}: ")
    if pw != getpass.getpass("Again: "):
        print("They did not match.")
        return 1
    set_password(a.file, a.user, pw)
    print(f"Set. {a.file} now has: {', '.join(sorted(load(a.file)['users']))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
