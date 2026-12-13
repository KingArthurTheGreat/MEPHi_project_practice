"""Conservative pair checks for demo mode and validation of LLM evidence."""
import re

from ..models import probability
from ..retrieval import normalize

THRESHOLD = .25
LLM_THRESHOLD = .32
# Compare operation markers on both sides. These are vetoes, never label predictions.
_OPERATIONS = (
    r"вход|войти|авторизац|доступ",
    r"парол", r"телефон", r"адрес", r"профил",
    r"платеж|оплат", r"спис|снял", r"чек", r"счет",
    r"достав|курьер|посыл|привез", r"отмен", r"перен|перемест",
    r"возврат|вернут|вернит|возмещ|компенс", r"оформ", r"статус|отслед", r"жд|ожида",
)
_MARKERS = [re.compile(r"\b(?:" + pattern + ")") for pattern in _OPERATIONS]
_RESOLVED = re.compile(
    r"\b(?:проблем\w* решен|уже (?:работает|исправ|получил)|все работает|"
    r"больше нет|нет проблем|не актуаль|не нужно|не хочу|не надо|не отменя)"
)
_STOP = {"хочу", "прошу", "нужно", "могу", "после", "сейчас", "опять", "снова", "помогите"}


def active_text(text: str) -> str:
    text = normalize(text)
    before, _, after = text.partition(" но ")
    if after and _RESOLVED.search(before):
        return after
    # Reimbursement of a duplicate charge stays part of that payment.
    if re.search(r"\b(?:спис|снял)", text) and re.search(r"\b(?:дважды|повторн|два раза)", text):
        text = re.sub(r"\bверни(?:те)?\b", "", text)
    return text


def transposition(a: str, b: str) -> bool:
    if len(a) != len(b):
        return False
    differences = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return (len(differences) == 2 and differences[1] == differences[0] + 1
            and a[differences[0]] == b[differences[1]] and a[differences[1]] == b[differences[0]])


def comparable(left: str, right: str, similarity: float, classes: list) -> bool:
    a, b = active_text(left), active_text(right)
    if _RESOLVED.search(a) or _RESOLVED.search(b):
        return False
    if not transposition(a, b) and any(bool(m.search(a)) != bool(m.search(b)) for m in _MARKERS):
        return False
    # Insertion/removal of a single negator can reverse even a near duplicate.
    if a != b and re.sub(r"\bне ", "", a) == re.sub(r"\bне ", "", b):
        return False
    if not (any(m.search(a) or m.search(b) for m in _MARKERS)
            or any(normalize(k) in a and normalize(k) in b
                   for c in classes for k in c.get("keywords", []))):
        return False
    words = [set(s.split()) - _STOP for s in (a, b)]
    if any(len(w) < 2 for w in words):
        return False
    shared = {w[:4] for w in words[0] if len(w) >= 4} & {w[:4] for w in words[1] if len(w) >= 4}
    return len(shared) >= 2 or similarity >= .62


def validate(result, allowed):
    if not isinstance(result, dict):
        raise ValueError("Ожидался JSON-объект согласованности.")
    ids = result.get("neighbor_ids")
    if (not isinstance(ids, list) or not all(isinstance(i, str) and i in allowed for i in ids)
            or len(ids) != len(set(ids)) or result.get("conflict") is not bool(ids)):
        raise ValueError("Конфликт требует уникальных ID соседей с другой меткой.")
    reason = result.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Нет обоснования согласованности.")
    return {"conflict": bool(ids), "neighbor_ids": ids, "reason": reason.strip(),
            "confidence": probability(result.get("confidence"))}


class ConsistencyAgent:
    name = "consistency"

    def run(self, record, semantic, index, spec, provider):
        neighbors = index.search(record, k=4)
        allowed = {n["id"] for n in neighbors if n["label"] != record.label and n["id"] != record.id}
        threshold = LLM_THRESHOLD if provider.mode == "llm" else THRESHOLD
        candidates = [n for n in neighbors if n["id"] in allowed and n["similarity"] >= threshold]
        if provider.mode == "llm" and (candidates or semantic["needs_neighbors"]):
            result = provider.ask(self.name, {
                "record": {"id": record.id, "text": record.text, "label": record.label},
                "neighbors": neighbors, "classes": spec["classes"], "rules": spec["rules"]})
        else:
            close = [n for n in candidates
                     if comparable(record.text, n["text"], n["similarity"], spec["classes"])]
            result = {
                "conflict": bool(close), "neighbor_ids": [n["id"] for n in close],
                "confidence": max((n["similarity"] for n in close), default=0.0),
                "reason": ("Совпадают признаки операции при разных метках. Требуется проверка."
                           if close else "Недостаточно оснований для конфликта среди найденных соседей.")}
        return {**validate(result, allowed), "neighbors": neighbors}
