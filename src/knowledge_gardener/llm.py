"""OpenAI-backed, structured tutoring decisions.

Only the current learner turn, saved mastery signals, and retrieved note excerpts
are sent to the model. The complete notes directory always remains local.
"""
from __future__ import annotations

import os
from typing import Protocol

from openai import OpenAI
from pydantic import BaseModel, Field

from .state import NoteHit


class TeachingPlan(BaseModel):
    target_topics: list[str] = Field(min_length=1, max_length=3)
    known_topics: list[str] = Field(max_length=6)
    knowledge_gaps: list[str] = Field(min_length=1, max_length=4)
    concept: str
    teaching_strategy: str
    explanation: str
    exercise: str
    contradictions: list[str]


class AnswerEvaluation(BaseModel):
    score: float = Field(ge=0, le=1)
    evaluation: str
    next_step: str


class TutorModel(Protocol):
    def plan(self, goal: str, progress: dict[str, float], notes: list[NoteHit]) -> TeachingPlan: ...

    def evaluate(self, concept: str, target_topic: str, answer: str) -> AnswerEvaluation: ...


class OpenAITutorModel:
    """Thin boundary around the Responses API, making the graph easy to test."""

    def __init__(self, model: str | None = None, client: OpenAI | None = None):
        if client is None and not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set. Export it before using kg-tutor.")
        self.client = client or OpenAI()
        self.model = model or os.environ.get("KG_TUTOR_MODEL", "gpt-5.6")

    def plan(self, goal: str, progress: dict[str, float], notes: list[NoteHit]) -> TeachingPlan:
        sources = "\n\n".join(f"SOURCE: {item['path']}\n{item['excerpt']}" for item in notes) or "No relevant notes were retrieved."
        response = self.client.responses.parse(
            model=self.model,
            input=[
                {"role": "system", "content": """You are Knowledge Gardener, an adaptive tutor. Create a single, small next teaching step. Ground factual claims in the supplied sources when available; do not claim a note contradicts you unless you can state the specific disagreement. Treat learner mastery scores as weak evidence, not certainty. Explain clearly, then ask exactly one answerable exercise. Return only the requested structured object."""},
                {"role": "user", "content": f"LEARNER GOAL:\n{goal}\n\nPRIOR MASTERY (0 to 1):\n{progress}\n\nRETRIEVED NOTES:\n{sources}"},
            ],
            text_format=TeachingPlan,
        )
        if response.output_parsed is None:
            raise RuntimeError("The model did not return a usable teaching plan.")
        return response.output_parsed

    def evaluate(self, concept: str, target_topic: str, answer: str) -> AnswerEvaluation:
        response = self.client.responses.parse(
            model=self.model,
            input=[
                {"role": "system", "content": """You are an encouraging but precise tutor. Evaluate only the learner's answer to the current concept. Give a score from 0 to 1: 0 means missing/misconception, around 0.5 means partly correct with a named missing piece, and 1 means it captures the key idea. Do not over-reward fluent but empty answers. Suggest one concrete next step."""},
                {"role": "user", "content": f"TARGET TOPIC: {target_topic}\nCURRENT CONCEPT: {concept}\nLEARNER ANSWER:\n{answer}"},
            ],
            text_format=AnswerEvaluation,
        )
        if response.output_parsed is None:
            raise RuntimeError("The model did not return a usable evaluation.")
        return response.output_parsed
