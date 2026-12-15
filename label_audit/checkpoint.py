"""Transactional checkpoints at audit stage and record boundaries."""
import json
import sqlite3
import time
from collections import Counter
from contextlib import contextmanager

from .models import digest


@contextmanager
def open_checkpoint(directory, signature, provider):
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "audit.sqlite3", timeout=1)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS metadata (signature TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS steps "
                       "(name TEXT PRIMARY KEY, result TEXT NOT NULL, usage TEXT NOT NULL, seconds REAL NOT NULL)")
            row = db.execute("SELECT signature FROM metadata").fetchone()
            expected = digest(signature)
            if row is None:
                if (directory / "report.json").exists():
                    raise ValueError("В папке уже есть отчёт другого запуска. Выберите отдельную --out.")
                db.execute("INSERT INTO metadata VALUES (?)", (expected,))
            elif row[0] != expected:
                raise ValueError("Данные или настройки отличаются от сохранённого запуска. Проверьте --out.")
        yield AuditCheckpoint(db, provider)
    except sqlite3.Error as exc:
        raise ValueError(f"Ошибка контрольной точки SQLite: {exc}") from exc
    finally:
        db.close()


class AuditCheckpoint:
    def __init__(self, db, provider):
        self.db = db
        self.provider = provider

    def step(self, key, function, *args):
        with self.db:
            # Reserve this step before invoking a potentially paid operation.
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute("SELECT result FROM steps WHERE name = ?", (key,)).fetchone()
            if row is not None:
                return json.loads(row[0])
            started = time.monotonic()
            before = self.provider.usage()
            result = function(*args)
            after = self.provider.usage()
            delta = {}
            for name in ("calls", "cache_hits", "input_tokens", "output_tokens", "estimated_cost"):
                a, b = before.get(name), after.get(name)
                delta[name] = b - a if a is not None and b is not None else None
            if "fixture_requests" in after:
                delta["fixture_requests"] = dict(Counter(after["fixture_requests"]) - Counter(before["fixture_requests"]))
            self.db.execute("INSERT INTO steps VALUES (?, ?, ?, ?)",
                            (key, json.dumps(result, ensure_ascii=False), json.dumps(delta), time.monotonic() - started))
            return result

    def totals(self):
        usage = self.provider.usage()
        elapsed = 0.0
        totals = {}
        for raw, seconds in self.db.execute("SELECT usage, seconds FROM steps WHERE name != 'export'"):
            elapsed += seconds
            for key, value in json.loads(raw).items():
                if key == "fixture_requests":
                    totals.setdefault(key, Counter()).update(value)
                    continue
                previous = totals.get(key, 0)
                totals[key] = previous + value if previous is not None and value is not None else None
        return {**usage, **totals}, round(elapsed, 6)
