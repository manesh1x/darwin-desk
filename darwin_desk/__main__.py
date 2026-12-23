"""Command line: python -m darwin_desk {run,grade,ask}"""

import argparse
import json
from pathlib import Path

import numpy as np

from .desk import run
from .exam_board import grade_desk
from .reading import stem, words
from .report import book, summarize, write
from .rules import Rule
from .world import day_to_date, from_files, simulate


def show(grades):
    print(f"{'news':<16}{'exam':<9}{'hired':>7}{'right':>7}{'result':>9}")
    for g in grades:
        news = "moves prices" if g["signal"] else "means nothing"
        print(f"{news:<16}{'yes' if g['gate'] else 'skipped':<9}{g['hired']:>7.1f}{g['good']:>7.1f}{g['total']:>9.0%}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="darwin_desk", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run", help="let the desk work through a whole market")
    go.add_argument("--seed", type=int, default=0, help="which invented market to use")
    go.add_argument("--news", type=Path, help="your own headlines: date, ticker, headline")
    go.add_argument("--prices", type=Path, help="your own prices: date, ticker, close")
    go.add_argument("--book", type=Path, default=Path("book.json"), help="where to save the rules it wrote")
    go.add_argument("--html", type=Path, help="also write the report page (runs the grading too)")
    exams = commands.add_parser("grade", help="test the desk on many invented markets")
    exams.add_argument("--markets", type=int, default=10)
    ask = commands.add_parser("ask", help="see what the saved rules make of a headline")
    ask.add_argument("headline")
    ask.add_argument("--book", type=Path, default=Path("book.json"))
    args = parser.parse_args(argv)

    if args.command == "grade":
        show(grade_desk(args.markets))
        return

    if args.command == "ask":
        if not args.book.exists():
            parser.error(f"{args.book} does not exist yet. Use the run command first")
        roots = frozenset(stem(w) for w in words(args.headline))
        hits = [d for d in json.loads(args.book.read_text()) if d["fired"] is None and Rule.from_dict(d).matches(roots)]
        print("\n".join(d["text"] for d in hits) or "No trade")
        return

    if bool(args.news) != bool(args.prices):
        parser.error("--news and --prices go together")
    world = from_files(args.news, args.prices) if args.news else simulate(seed=args.seed)
    career = run(world, seed=args.seed)
    for day, what, text in career.journal:
        if what != "rejected":
            print(f"{day_to_date(world, day):%Y-%m}  {what:<6} {text}")
    print(f"\n{career.tested} finalists tested, {len(career.staff)} hired")
    print(f"Paper result after costs: {np.prod(1 + career.returns) - 1:+.0%}")
    args.book.write_text(json.dumps(book(world, career), indent=2))
    print(f"Rules saved to {args.book}")
    if args.html:
        write(summarize(world, career, grade_desk()), args.html)
        print(f"Page saved to {args.html}")


if __name__ == "__main__":
    main()
