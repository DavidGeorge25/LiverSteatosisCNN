"""Cases, regions and the activity log, in one SQLite file.

The log is append-only: triggers refuse any update or delete, so a signed
result and everything done to it stay on record.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL, kind TEXT, width INT, height INT, mpp REAL,
  mpp_source TEXT, sha256 TEXT, bytes INT, grp TEXT DEFAULT '', notes TEXT DEFAULT '', status TEXT NOT NULL,
  error TEXT, done INT DEFAULT 0, total INT DEFAULT 0, created TEXT, finished TEXT, model TEXT, summary TEXT,
  checks TEXT, signed TEXT);
CREATE TABLE IF NOT EXISTS regions (
  id TEXT PRIMARY KEY, case_id TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE, kind TEXT NOT NULL,
  label TEXT, points TEXT NOT NULL, created TEXT);
CREATE TABLE IF NOT EXISTS log (
  n INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT NOT NULL, case_id TEXT, case_name TEXT, who TEXT, what TEXT NOT NULL, detail TEXT);
CREATE TRIGGER IF NOT EXISTS log_no_update BEFORE UPDATE ON log BEGIN SELECT RAISE(ABORT, 'the log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS log_no_delete BEFORE DELETE ON log BEGIN SELECT RAISE(ABORT, 'the log is append-only'); END;
"""
JSON = ("model", "summary", "checks", "signed")
now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
new_id = lambda: secrets.token_hex(6)


class Store:
    def __init__(self, path: Path):
        self.path = str(path)
        with self._db() as db:
            db.executescript("PRAGMA journal_mode=WAL;" + SCHEMA)

    def _db(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def _all(self, sql, *a) -> list[dict]:
        db = self._db()
        try:
            return [dict(r) for r in db.execute(sql, a)]
        finally:
            db.close()

    def _run(self, sql, *a) -> int:
        db = self._db()
        try:
            with db:
                return db.execute(sql, a).rowcount
        finally:
            db.close()

    @staticmethod
    def _case(r: dict) -> dict:
        return {**r, **{k: json.loads(r[k]) if r[k] else None for k in JSON}}

    def cases(self) -> list[dict]:
        return [self._case(r) for r in self._all("SELECT * FROM cases ORDER BY created DESC, rowid DESC")]

    def case(self, cid: str) -> dict:
        r = self._all("SELECT * FROM cases WHERE id=?", cid)
        if not r:
            raise KeyError(cid)
        return self._case(r[0])

    def add(self, **f) -> None:
        f = {"created": now(), **f}
        self._run(f"INSERT INTO cases ({','.join(f)}) VALUES ({','.join('?' * len(f))})", *f.values())

    def set(self, cid: str, where: str = "", **f) -> bool:
        """Update a case. `where` (fixed text only) makes a change of state conditional."""
        v = [json.dumps(x) if k in JSON and x is not None else x for k, x in f.items()]
        return bool(self._run(f"UPDATE cases SET {','.join(k + '=?' for k in f)} WHERE id=?" + (f" AND {where}" if where else ""), *v, cid))

    def delete(self, cid: str) -> None:
        self._run("DELETE FROM cases WHERE id=?", cid)

    def regions(self, cid: str) -> list[dict]:
        return [{**r, "points": json.loads(r["points"])} for r in self._all("SELECT * FROM regions WHERE case_id=? ORDER BY rowid", cid)]

    def add_region(self, cid, kind, label, points) -> str:
        rid = new_id()
        self._run("INSERT INTO regions VALUES (?,?,?,?,?,?)", rid, cid, kind, label, json.dumps(points), now())
        return rid

    def delete_region(self, cid, rid) -> bool:
        return bool(self._run("DELETE FROM regions WHERE id=? AND case_id=?", rid, cid))

    def log(self, case: dict | None, who: str, what: str, detail: str = "") -> None:
        self._run("INSERT INTO log (at,case_id,case_name,who,what,detail) VALUES (?,?,?,?,?,?)", now(),
                  case and case["id"], case and case["name"], who or "", what, detail)

    def history(self, cid: str) -> list[dict]:
        return self._all("SELECT at,who,what,detail FROM log WHERE case_id=? ORDER BY n DESC", cid)
