"""CLI: python main.py ["question"] | --file FILE"""
import sys
from pathlib import Path

from rag import Assistant


def show(result: dict) -> None:
    print(f"\nQUESTION: {result['question']}")
    for i, c in enumerate(result["retrieved"], 1):
        print(f"  CHUNK {i} [{c['source']}, distance {c['distance']}]: {c['text']}")
    print(f"ANSWER ({result['mode']}): {result['answer']}")


if __name__ == "__main__":
    assistant = Assistant()
    args = sys.argv[1:]
    if args[:1] == ["--file"]:
        for q in Path(args[1]).read_text(encoding="utf-8").splitlines():
            if q.strip():
                show(assistant.ask(q.strip()))
    else:
        show(assistant.ask(" ".join(args) or input("Question: ")))
