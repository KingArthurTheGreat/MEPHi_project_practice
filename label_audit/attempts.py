"""Durable chat accounting independent of the transaction for an audit row."""
import json
import math
import sqlite3
import time
from collections import Counter
from contextlib import closing, contextmanager

from .provider import BudgetExceeded, OpenAICompatibleProvider, RateLimitExceeded


@contextmanager
def track_attempts(directory, provider, limit):
    """Only the experiment runner opts in. Each method has its own cold cache."""
    if not isinstance(provider, OpenAICompatibleProvider):
        yield None
        return
    path = directory / "attempts.sqlite3"
    if not path.exists() and (provider.cache_dir.exists() or provider.calls):
        raise ValueError("Нет журнала попыток для существующего кэша.")
    try:
        with closing(sqlite3.connect(path)) as db:
            journal = AttemptJournal(db, provider.cache_dir, limit)
            # Keep the marker even if the first response was a 429 with no cache file.
            provider.cache_dir.mkdir(exist_ok=True)
            provider.calls = journal.calls
            provider.journal = journal
            try:
                yield journal
            finally:
                provider.journal = None
    except sqlite3.Error as exc:
        raise ValueError(f"Ошибка журнала попыток SQLite: {exc}") from exc


class AttemptJournal:
    def __init__(self, db, cache, limit):
        self.db = db
        self.cache = cache
        self.limit = limit
        db.execute("CREATE TABLE IF NOT EXISTS attempts (request TEXT, number INTEGER, "
                   "status TEXT, retry_at REAL, hits INTEGER DEFAULT 0, PRIMARY KEY(request, number))")
        self.calls = db.execute("SELECT count(*) FROM attempts").fetchone()[0]
        # Atomic cache publication can precede a crash before the status update.
        for key, number, status in db.execute(
                "SELECT request, number, status FROM attempts WHERE status IN ('pending', 'cached') "
                "AND number = (SELECT max(b.number) FROM attempts b WHERE b.request = attempts.request)"
        ).fetchall():
            if (cache / (key + ".json")).exists():
                if status == "pending":
                    self.cached(key, number)
            elif status == "cached":
                raise ValueError("Отсутствует сохранённый ответ провайдера.")

    def check(self, key):
        number, retry_at = self.db.execute(
            "SELECT count(*), max(retry_at) FROM attempts WHERE request=?", (key,)).fetchone()
        if number >= self.limit:
            raise BudgetExceeded("Лимит попыток запроса исчерпан с учётом предыдущих запусков.")
        if retry_at and retry_at > time.time():
            raise RateLimitExceeded(f"HTTP 429. Повторите через {math.ceil(retry_at - time.time())} сек.")
        return number + 1

    def begin(self, key):
        number = self.check(key)
        with self.db:
            self.db.execute("INSERT INTO attempts(request, number, status) VALUES (?, ?, 'pending')",
                            (key, number))
        return number

    def rate_limited(self, key, number, delay):
        with self.db:
            self.db.execute("UPDATE attempts SET status='429', retry_at=? WHERE request=? AND number=?",
                            (time.time() + delay, key, number))

    def cached(self, key, number):
        with self.db:
            self.db.execute("UPDATE attempts SET status='cached' WHERE request=? AND number=?", (key, number))

    def hit(self, key):
        with self.db:
            if self.db.execute("UPDATE attempts SET hits=hits+1 WHERE request=? AND status='cached'",
                               (key,)).rowcount != 1:
                raise ValueError("Ответ кэша без подтверждённой попытки.")

    def totals(self, usage):
        """Count each reservation once. A hit is never a second token charge."""
        statuses = Counter()
        retries = hits = inputs = outputs = missing = 0
        for key, number, status, count in self.db.execute("SELECT request, number, status, hits FROM attempts"):
            statuses[status] += 1
            retries += number > 1
            hits += count
            if status == "cached":
                tokens = json.loads((self.cache / (key + ".json")).read_bytes())["usage"]
                if "prompt_tokens" in tokens and "completion_tokens" in tokens:
                    inputs += int(tokens["prompt_tokens"])
                    outputs += int(tokens["completion_tokens"])
                else:
                    missing += 1
        complete = not (statuses["pending"] or statuses["429"] or missing)
        return {**usage, "calls": sum(statuses.values()), "retries": retries, "cache_hits": hits,
                "http_429": statuses["429"], "unconfirmed": statuses["pending"],
                "known_input_tokens": inputs, "known_output_tokens": outputs,
                "input_tokens": inputs if complete else None, "output_tokens": outputs if complete else None,
                "estimated_cost": None,
                "note": "calls включает начатые попытки. Токены из кэша успешных ответов учтены один раз. "
                        "При неполных данных итог неизвестен."}
