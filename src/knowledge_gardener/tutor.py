"""The LangGraph workflow and deliberately inspectable tutoring policies."""
from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from .llm import OpenAITutorModel, TutorModel
from .state import NoteHit, TutorState
from .storage import ProgressStore

STOP_WORDS = {"a", "an", "and", "are", "about", "basic", "but", "can", "for", "i", "in", "is", "it", "know", "my", "not", "of", "or", "the", "to", "want", "with", "you"}


def _terms(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-zA-Z][a-zA-Z-]{2,}", text.lower()) if word not in STOP_WORDS}


def retrieve_notes(notes_dir: str, query: str, limit: int = 4) -> list[NoteHit]:
    query_terms = _terms(query)
    hits: list[NoteHit] = []
    for path in Path(notes_dir).rglob("*.md"):
        if ".knowledge-gardener" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        score = len(query_terms & _terms(text))
        if score:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            relevant = next((line for line in lines if query_terms & _terms(line)), text[:400])
            hits.append({"path": str(path), "excerpt": relevant[:500], "score": float(score)})
    return sorted(hits, key=lambda hit: hit["score"], reverse=True)[:limit]


def understand_goal(state: TutorState) -> dict:
    return {"goal": state["user_input"]}


def retrieve_context(state: TutorState) -> dict:
    store = ProgressStore(state["notes_dir"])
    return {"retrieved_notes": retrieve_notes(state["notes_dir"], state["goal"]), "prior_progress": store.mastery(state["session_id"])}


def diagnose_gap(state: TutorState, model: TutorModel) -> dict:
    plan = model.plan(state["goal"], state["prior_progress"], state["retrieved_notes"])
    return plan.model_dump()


def choose_strategy(state: TutorState) -> dict:
    return {}  # The structured plan makes this policy explicit; retained as a graph node to study.


def teach(state: TutorState) -> dict:
    return {"explanation": state["explanation"]}


def ask_exercise(state: TutorState) -> dict:
    return {"exercise": state["exercise"]}


def evaluate_answer(state: TutorState, model: TutorModel) -> dict:
    return model.evaluate(state["concept"], state["target_topics"][0], state["user_input"]).model_dump()


def update_knowledge_graph(state: TutorState) -> dict:
    ProgressStore(state["notes_dir"]).update_concept(state["session_id"], state["concept"], state["score"], state["user_input"])
    return {}


def suggest_next_step(state: TutorState) -> dict:
    if state["score"] >= 0.75:
        next_topic = {"sequence representations": "attention", "attention": "attention scores"}.get(state["concept"], state["target_topics"][0])
        return {"next_step": f"You are ready to move to {next_topic}."}
    return {"next_step": f"Stay with {state['concept']}: reread the explanation, then answer the same question using one concrete example."}


def route_turn(state: TutorState) -> str:
    return "evaluate_answer" if state["turn_type"] == "answer" else "understand_goal"


def build_tutor_graph(model: TutorModel | None = None):
    model = model or OpenAITutorModel()
    graph = StateGraph(TutorState)
    graph.add_node("understand_goal", understand_goal)
    graph.add_node("retrieve_context", retrieve_context)
    graph.add_node("diagnose_gap", lambda state: diagnose_gap(state, model))
    graph.add_node("choose_strategy", choose_strategy)
    graph.add_node("teach", teach)
    graph.add_node("ask_exercise", ask_exercise)
    graph.add_node("evaluate_answer", lambda state: evaluate_answer(state, model))
    graph.add_node("update_knowledge_graph", update_knowledge_graph)
    graph.add_node("suggest_next_step", suggest_next_step)
    graph.add_conditional_edges(START, route_turn)
    graph.add_edge("understand_goal", "retrieve_context")
    graph.add_edge("retrieve_context", "diagnose_gap")
    graph.add_edge("diagnose_gap", "choose_strategy")
    graph.add_edge("choose_strategy", "teach")
    graph.add_edge("teach", "ask_exercise")
    graph.add_edge("ask_exercise", END)
    graph.add_edge("evaluate_answer", "update_knowledge_graph")
    graph.add_edge("update_knowledge_graph", "suggest_next_step")
    graph.add_edge("suggest_next_step", END)
    return graph.compile()


def start_session(notes_dir: str, goal: str, session_id: str | None = None, model: TutorModel | None = None) -> TutorState:
    session_id = session_id or uuid4().hex[:12]
    store = ProgressStore(notes_dir)
    store.record_interaction(session_id, "user", goal)
    state = build_tutor_graph(model).invoke({"notes_dir": notes_dir, "session_id": session_id, "turn_type": "goal", "user_input": goal})
    store.save_session(session_id, state["concept"], state["target_topics"][0])
    return state


def submit_answer(notes_dir: str, session_id: str, answer: str, model: TutorModel | None = None) -> TutorState:
    store = ProgressStore(notes_dir)
    concept, target_topic = store.session(session_id)
    store.record_interaction(session_id, "user", answer)
    return build_tutor_graph(model).invoke({"notes_dir": notes_dir, "session_id": session_id, "turn_type": "answer", "user_input": answer, "concept": concept, "target_topics": [target_topic]})
