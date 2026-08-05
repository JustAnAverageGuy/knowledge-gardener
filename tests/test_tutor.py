from knowledge_gardener.llm import AnswerEvaluation, TeachingPlan
from knowledge_gardener.tutor import start_session, submit_answer


class FakeTutorModel:
    def plan(self, goal, progress, notes):
        return TeachingPlan(target_topics=["transformers"], known_topics=["neural networks"], knowledge_gaps=["sequence representations"], concept="sequence representations", teaching_strategy="explain a bottleneck", explanation="A fixed-size summary can lose detail.", exercise="Why can a fixed-size vector lose detail?", contradictions=[])

    def evaluate(self, concept, target_topic, answer):
        return AnswerEvaluation(score=0.8, evaluation="Correct: you named the bottleneck.", next_step="Learn attention.")


def test_goal_then_answer_updates_a_concept_map(tmp_path):
    (tmp_path / "transformers.md").write_text("# Transformers\nAttention helps a model select relevant tokens.")
    model = FakeTutorModel()
    initial = start_session(str(tmp_path), "I want to understand transformers. I know basic neural networks but not attention.", "learner", model)
    assert initial["concept"] == "sequence representations"
    assert "Exercise:" not in initial["exercise"]
    result = submit_answer(str(tmp_path), "learner", "A fixed vector compresses a long sentence and can lose information.", model)
    assert result["score"] > 0
    assert "next_step" in result
