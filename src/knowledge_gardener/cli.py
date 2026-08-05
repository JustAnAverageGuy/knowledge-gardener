import argparse
from pathlib import Path

from .storage import ProgressStore
from .tutor import start_session, submit_answer


def _notes_dir(value: str) -> str:
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"Not a directory: {path}")
    return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="A local LangGraph tutor for Markdown notes.")
    commands = parser.add_subparsers(dest="command", required=True)
    learn = commands.add_parser("learn")
    learn.add_argument("notes_dir", type=_notes_dir)
    learn.add_argument("goal")
    learn.add_argument("--session")
    answer = commands.add_parser("answer")
    answer.add_argument("notes_dir", type=_notes_dir)
    answer.add_argument("session_id")
    answer.add_argument("answer")
    show_map = commands.add_parser("map")
    show_map.add_argument("notes_dir", type=_notes_dir)
    show_map.add_argument("session_id")
    args = parser.parse_args()
    try:
        if args.command == "learn":
            state = start_session(args.notes_dir, args.goal, args.session)
            print(f"session_id: {state['session_id']}\n\n{state['explanation']}\n\nExercise: {state['exercise']}\n\nConcept: {state['concept']}")
        elif args.command == "answer":
            state = submit_answer(args.notes_dir, args.session_id, args.answer)
            print(f"{state['evaluation']}\nMastery signal: {state['score']:.0%}\nNext step: {state['next_step']}")
        else:
            rows = ProgressStore(args.notes_dir).concept_map(args.session_id)
            print("Concept map")
            for concept, mastery, evidence in rows:
                print(f"- {concept}: {mastery:.0%} — {evidence}")
    except RuntimeError as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
