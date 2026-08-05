from typing import Literal, TypedDict


class NoteHit(TypedDict):
    path: str
    excerpt: str
    score: float


class TutorState(TypedDict, total=False):
    notes_dir: str
    session_id: str
    turn_type: Literal["goal", "answer"]
    user_input: str
    goal: str
    known_topics: list[str]
    target_topics: list[str]
    retrieved_notes: list[NoteHit]
    prior_progress: dict[str, float]
    knowledge_gaps: list[str]
    contradictions: list[str]
    teaching_strategy: str
    concept: str
    explanation: str
    exercise: str
    evaluation: str
    score: float
    next_step: str
