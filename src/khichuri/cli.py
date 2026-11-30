"""Command line: ``khichuri {analyze,translit,normalize,banglish,sound} [TEXT]``.

Text comes from the argument, from stdin (one line at a time), or from a CSV/JSONL file with
``--input``, in which case a new column ``<column>_<command>`` is added to every row.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from khichuri import __version__
from khichuri.lid import analyze
from khichuri.normalize import normalize_bangla
from khichuri.sound import sound
from khichuri.transliterate import to_banglish, transliterate

COMMANDS = {
    "analyze": "tag each word as bn (Bangla script), bn-Latn (Banglish) or en",
    "translit": "convert Banglish words to Bangla script, keeping English",
    "normalize": "canonicalize Bangla Unicode",
    "banglish": "convert Bangla script to Banglish",
    "sound": "write text in either script as Dhwanilipi sound symbols",
}


def _tagged(text: str) -> str:
    """``ami/bn-Latn phone/en ,/-``: compact one-line form used in batch output."""
    return " ".join(f"{t.text}/{t.lang or '-'}" for t in analyze(text))


def _function(args: argparse.Namespace) -> Callable[[str], str]:
    if args.command == "analyze":
        return _tagged
    if args.command == "translit":
        return transliterate
    if args.command == "normalize":
        return lambda text: normalize_bangla(text, digits=args.digits)
    if args.command == "sound":
        return sound
    return to_banglish


def _print_analysis(text: str, as_json: bool) -> None:
    tokens = analyze(text)
    if as_json:
        print(json.dumps([asdict(t) for t in tokens], ensure_ascii=False, indent=2))
        return
    for t in tokens:
        if t.lang:
            print(f"{t.text}\t{t.lang}\t{t.confidence:.2f}")


def _process_file(fn: Callable[[str], str], args: argparse.Namespace) -> None:
    new_column = f"{args.column}_{args.command}"
    out = args.output.open("w", newline="", encoding="utf-8") if args.output else sys.stdout
    try:
        with args.input.open(newline="", encoding="utf-8-sig") as src:
            if args.input.suffix.lower() == ".jsonl":
                for line in src:
                    if line.strip():
                        row = json.loads(line)
                        row[new_column] = fn(row.get(args.column) or "")
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                return
            reader = csv.DictReader(src)
            fields = list(reader.fieldnames or [])
            if args.column not in fields:
                raise SystemExit(f"khichuri: column {args.column!r} not in {fields}")
            writer = csv.DictWriter(out, fieldnames=[*fields, new_column])
            writer.writeheader()
            for row in reader:
                row[new_column] = fn(row[args.column] or "")
                writer.writerow(row)
    finally:
        if args.output:
            out.close()


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # Bangla on Windows consoles

    parser = argparse.ArgumentParser(prog="khichuri", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"khichuri {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in COMMANDS.items():
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.add_argument("text", nargs="?", help="text to process (default: read stdin lines)")
        p.add_argument("--input", type=Path, help="CSV or .jsonl file to process row by row")
        p.add_argument("--column", default="text", help="column/field to read (default: text)")
        p.add_argument("--output", type=Path, help="where to write the file (default: stdout)")
        if name == "analyze":
            p.add_argument("--json", action="store_true", help="print tokens as JSON")
        if name == "normalize":
            p.add_argument("--digits", choices=["keep", "ascii", "bangla"], default="keep")
    args = parser.parse_args(argv)
    fn = _function(args)

    if args.input:
        _process_file(fn, args)
    elif args.text is not None:
        if args.command == "analyze":
            _print_analysis(args.text, args.json)
        else:
            print(fn(args.text))
    else:
        for line in sys.stdin:
            print(fn(line.rstrip("\n")))


if __name__ == "__main__":
    main()
