"""LangGraph workflow shared by the initial audit and feedback-driven checks."""

from dataclasses import dataclass
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

from .agents.arbiter import ArbiterAgent
from .agents.consistency import ConsistencyAgent
from .agents.semantic import SemanticAgent
from .models import Record
from .retrieval import NeighborIndex


@dataclass
class AuditContext:
    spec: dict
    provider: object
    index: NeighborIndex
    arbitration: str = "full"


class RecordState(TypedDict, total=False):
    record: Record
    semantic: dict
    consistency: dict
    decision: dict


def semantic_check(state: RecordState, runtime: Runtime[AuditContext]):
    ctx = runtime.context
    neighbors = state["consistency"]["neighbors"] if "consistency" in state else None
    return {"semantic": SemanticAgent().run(state["record"], ctx.spec, ctx.provider, neighbors=neighbors)}


def consistency_check(state: RecordState, runtime: Runtime[AuditContext]):
    ctx = runtime.context
    return {"consistency": ConsistencyAgent().run(
        state["record"], state["semantic"], ctx.index, ctx.spec, ctx.provider
    )}


def arbitration_step(state: RecordState, runtime: Runtime[AuditContext]):
    semantic = state["semantic"]
    if (runtime.context.arbitration == "selective"
            and semantic["labels"] == [state["record"].label]
            and semantic["confidence"] >= 0.85
            and not semantic["needs_neighbors"]
            and not state["consistency"]["conflict"]):
        return "keep_existing"
    return "arbitrate"


def keep_existing(state: RecordState):
    return {"decision": {"action": "keep", "proposed_label": state["record"].label,
                         "confidence": state["semantic"]["confidence"],
                         "reason": "Семантическая проверка поддерживает исходную метку. "
                                   "Проверка соседей не выявила конфликта. Арбитр пропущен."}}


def arbitrate(state: RecordState, runtime: Runtime[AuditContext]):
    ctx = runtime.context
    return {"decision": ArbiterAgent().run(
        state["record"], state["semantic"], state["consistency"], ctx.spec, ctx.provider,
        recheck_allowed="decision" not in state,
    )}


def verify_change(state: RecordState, runtime: Runtime[AuditContext]):
    ctx = runtime.context
    return {"decision": ArbiterAgent().verify_change(
        state["record"], state["decision"], ctx.spec, ctx.provider
    )}


def next_step(state: RecordState, runtime: Runtime[AuditContext]):
    if state["decision"]["action"] == "change" and runtime.context.arbitration == "verify_changes":
        return "verify_change"
    return "recheck" if state["decision"]["action"] == "recheck" else END


def build_record_graph():
    graph = StateGraph(RecordState, context_schema=AuditContext)
    graph.add_node("semantic_check", semantic_check)
    graph.add_node("consistency_check", consistency_check)
    graph.add_node("arbitrate", arbitrate)
    graph.add_node("verify_change", verify_change)
    graph.add_edge("verify_change", END)
    graph.add_node("recheck", semantic_check)
    graph.add_edge(START, "semantic_check")
    graph.add_edge("semantic_check", "consistency_check")
    graph.add_node("keep_existing", keep_existing)
    graph.add_conditional_edges("consistency_check", arbitration_step, ["arbitrate", "keep_existing"])
    graph.add_edge("keep_existing", END)
    graph.add_conditional_edges("arbitrate", next_step, ["recheck", "verify_change", END])
    graph.add_edge("recheck", "arbitrate")
    return graph.compile()


record_graph = build_record_graph()
