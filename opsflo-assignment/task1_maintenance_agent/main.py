"""CLI: python main.py ["complaint"] | --file FILE | --list"""
import argparse
import json
from pathlib import Path

from classifier import classify
from database import fetch_all, save


def process(complaint: str) -> None:
    try:
        record = classify(complaint)
    except ValueError as error:
        print(json.dumps({"complaint": complaint, "error": str(error)}, indent=2))
        return
    print(json.dumps({"id": save(record), **record.model_dump()}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Maintenance complaint agent")
    parser.add_argument("complaint", nargs="?")
    parser.add_argument("--file", help="one complaint per line")
    parser.add_argument("--list", action="store_true", help="show stored records")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(fetch_all(), indent=2))
    elif args.file:
        for line in Path(args.file).read_text(encoding="utf-8").splitlines():
            if line.strip():
                process(line)
    else:
        process(args.complaint or input("Enter maintenance complaint: "))


if __name__ == "__main__":
    main()
