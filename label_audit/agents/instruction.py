import re
import unicodedata
from itertools import combinations

from ..models import digest, validate_taxonomy


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(text.split())


def similarity(left, right):
    """Dice coefficient on unique words, ignoring order and punctuation."""
    a, b = (set(re.findall(r"\w+", normalize(t))) for t in (left, right))
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0


THRESHOLD = 0.85


class InstructionAgent:
    """Ковалев Илья. Проверка инструкции и поиск пересечений."""
    name = "instruction"

    def run(self, taxonomy, provider):
        validate_taxonomy(taxonomy)
        classes = taxonomy["classes"]
        keywords = {c["id"]: {normalize(k) for k in c.get("keywords", [])} - {""}
                    for c in classes}
        overlaps, issues, questions = [], [], []
        for left, right in combinations(classes, 2):
            pair = f"{left['id']} / {right['id']}"
            common = keywords[left["id"]] & keywords[right["id"]]
            reasons = []
            if common:
                words = ", ".join(sorted(common))
                overlaps.append(f"{pair}: совпадают признаки {words}")
                reasons.append(f"совпадают признаки {words}")
            if normalize(left["name"]) == normalize(right["name"]):
                reasons.append("совпадают названия")
            score = similarity(left["definition"], right["definition"])
            if score >= THRESHOLD:
                reasons.append(f"сходство определений по словам {score:.0%}")
            if reasons:
                issues.append(f"{pair}: " + "; ".join(reasons))
                questions.append(f"{pair}: какой признак отличает эти классы? "
                                 "Приведите по одному пограничному примеру для каждого.")
        if provider.mode == "llm":
            response = provider.ask(self.name, {"taxonomy": taxonomy, "keyword_overlaps": overlaps})
            if not isinstance(response, dict) or not all(
                isinstance(response.get(k), list) and all(isinstance(v, str) for v in response[k])
                for k in ("issues", "questions")
            ):
                raise ValueError("Агент инструкции нарушил контракт.")
            issues.extend(response["issues"])
            questions.extend(response["questions"])
        return {"version": taxonomy["version"], "sha256": digest(taxonomy),
                "classes": classes, "rules": taxonomy["rules"],
                "issues": list(dict.fromkeys(issues)), "questions": list(dict.fromkeys(questions))}
