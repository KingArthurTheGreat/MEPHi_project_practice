from ..provider import InvalidModelResponse


QUEUE_GOALS = ("errors", "ambiguous", "coverage")


def validate_queue_goal(goal):
    if goal not in QUEUE_GOALS:
        raise ValueError("Неизвестная цель очереди.")


class QueueAgent:
    """Owner proposal: Курилов Максим. Tool: budgeted selection and feedback routing."""
    name = "queue"

    @staticmethod
    def score(finding):
        decision = finding["decision"]
        base = {"change": 3.0, "review": 2.0, "keep": 0.0}[decision["action"]]
        return base + 0.4 * float(finding["consistency"]["conflict"]) + 0.3 * decision["confidence"]

    def run(self, findings, provider, budget=20, reviewed_ids=None, related_ids=None, goal="coverage"):
        if not isinstance(budget, int) or not 1 <= budget <= 500:
            raise ValueError("Бюджет проверки должен быть от 1 до 500.")
        validate_queue_goal(goal)
        reviewed = set(reviewed_ids or [])
        related = set(related_ids or [])
        candidates = [x for x in findings if x["id"] not in reviewed and (x["decision"]["action"] != "keep" or x["id"] in related)]
        if goal != "coverage":
            priorities = ("change", "review", "keep") if goal == "errors" else ("review", "change", "keep")

            def priority(item):
                decision = item["decision"]
                confidence = decision["confidence"]
                if goal == "ambiguous" and decision["action"] == "review":
                    confidence = -confidence
                return priorities.index(decision["action"]), -confidence, item["id"] not in related, item["id"]

            ordered = [item["id"] for item in sorted(candidates, key=priority)]
            reason = ("Сначала предложения исправить метку, начиная с наиболее уверенных."
                      if goal == "errors" else
                      "Сначала спорные обращения, начиная с наименьшей уверенности в итоговой метке.")
            return {"goal": goal, "selected_ids": ordered[:budget], "remaining_ids": ordered[budget:],
                    "budget": budget, "candidate_count": len(ordered), "reason": reason,
                    "related_ids": sorted(related - reviewed)}
        ranked = sorted(candidates, key=lambda x: (-(self.score(x) + (1 if x["id"] in related else 0)), x["id"]))
        related_ranked = [item for item in ranked if item["id"] in related]

        def local_selection():
            # Feedback targets consume available slots first so the reviewed group is not
            # displaced by unrelated high-scoring findings when the budget is tight.
            selected, deferred, covered = [], [], set()
            selected_ids = set()
            for item in related_ranked[:budget]:
                if item["id"] not in selected_ids:
                    selected.append(item["id"])
                    selected_ids.add(item["id"])
                covered.update(n["id"] for n in item["consistency"]["neighbors"] if n["similarity"] >= 0.9)

            # Greedy coverage: postpone an almost duplicate item until other groups are seen.
            for item in ranked:
                if len(selected) >= budget:
                    break
                if item["id"] in selected_ids:
                    continue
                if item["id"] in covered:
                    deferred.append(item)
                else:
                    selected.append(item["id"])
                    selected_ids.add(item["id"])
                covered.update(n["id"] for n in item["consistency"]["neighbors"] if n["similarity"] >= 0.9)
                if len(selected) >= budget:
                    break
            for item in deferred:
                if len(selected) >= budget:
                    break
                if item["id"] not in selected_ids:
                    selected.append(item["id"])
                    selected_ids.add(item["id"])
            return selected[:budget]

        if provider.mode == "llm" and ranked:
            selection_size = min(budget, len(ranked), 80)
            required_related = related_ranked[:selection_size]
            required_ids = {item["id"] for item in required_related}
            compact_items = required_related + [item for item in ranked if item["id"] not in required_ids]
            compact_items = compact_items[:80]
            compact = [{"id": x["id"], "text": x["text"], "decision": x["decision"],
                        "conflict_ids": x["consistency"]["neighbor_ids"]} for x in compact_items]
            response_issue = None
            try:
                result = provider.ask(self.name, {"candidates": compact, "budget": budget,
                                      "selection_size": selection_size,
                                      "reviewed_ids": sorted(reviewed), "related_ids": sorted(related)})
            except InvalidModelResponse as exc:
                # Classification is already complete. Only queue ordering uses the local fallback.
                result = None
                response_issue = str(exc)
            ids = result.get("selected_ids") if isinstance(result, dict) else None
            allowed = {x["id"] for x in compact}
            valid_answer = (isinstance(ids, list) and len(ids) == selection_size
                            and all(isinstance(x, str) and x in allowed for x in ids)
                            and len(ids) == len(set(ids)) and required_ids.issubset(ids)
                            and isinstance(result.get("reason"), str))
            if valid_answer:
                reason = result["reason"]
            else:
                ids = local_selection()
                missing_related = (isinstance(result, dict) and isinstance(result.get("selected_ids"), list)
                                   and not required_ids.issubset(
                                       item for item in result["selected_ids"] if isinstance(item, str)
                                   ))
                if response_issue:
                    reason = response_issue + " "
                elif missing_related:
                    reason = "Ответ пропустил связанные с ответом человека строки. "
                else:
                    reason = "Ответ агента очереди не прошёл проверку. "
                reason += "Применена локальная очередь из допустимых строк; решения проверяющих агентов сохранены."
        else:
            ids = local_selection()
            reason = "Сначала связанные с ответом человека строки (в пределах бюджета), затем вероятные ошибки; почти дубликаты отложены ради покрытия."
        return {"selected_ids": ids, "remaining_ids": [x["id"] for x in ranked if x["id"] not in ids],
                "budget": budget, "candidate_count": len(candidates), "reason": reason,
                "related_ids": sorted(related - reviewed)}

    def feedback_targets(self, finding, findings):
        # This routes a fresh review; it never silently propagates a new label to neighbors.
        direct = {x["id"] for x in finding["consistency"]["neighbors"] if x["similarity"] >= 0.62}
        reverse = {x["id"] for x in findings if any(n["id"] == finding["id"] and n["similarity"] >= 0.62 for n in x["consistency"]["neighbors"])}
        return sorted((direct | reverse) - {finding["id"]})
