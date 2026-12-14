import argparse
import asyncio
from pathlib import Path
from typing import get_args

from app.bootstrap import create_app
from domain.entities.dialog import Question
from domain.entities.errors import ProviderError
from domain.entities.search import Edition, Expansion, Scope
from evaluation.dataset import load_baseline, load_cases
from evaluation.judge import print_metrics, summarize
from evaluation.report import read_grades, report_data, write_report
from evaluation.runner import run_cases, total_cost
from infrastructure.config.settings import DATA, ROOT
from infrastructure.rag.ocr import OCR
from usecases.agent import Agent
from usecases.baseline import Baseline


def parse_args():
    parser = argparse.ArgumentParser(description="Ассистент по правилам «Дюны»")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Индексация через Polza с сохранением в локальном Qdrant")
    traces = commands.add_parser("traces", help="Прогон открытых вопросов")
    traces.add_argument("--system", choices=("agent", "baseline"), default="agent")
    report = commands.add_parser("report", help="Проверить прогон по JSON без API")
    report.add_argument("file", type=Path)
    report.add_argument("--ratings", type=Path, help="JSON с оценками для пересчёта метрик")
    traces.add_argument("--ids", nargs="+")
    traces.add_argument("--lexical", action="store_true", help="Без эмбеддингов")
    for name in ("search", "symbols", "ask"):
        cmd = commands.add_parser(name)
        cmd.add_argument("query")
        cmd.add_argument("--edition", choices=get_args(Edition), required=name != "ask")
        cmd.add_argument("--players", choices=(1, 2, 3, 4, 6), type=int)
        group = cmd.add_mutually_exclusive_group()
        group.add_argument(
            "--expansion", choices=get_args(Expansion), action="append", dest="expansions"
        )
        group.add_argument("--base-only", action="store_const", const=[], dest="expansions")
        if name == "search":
            cmd.add_argument("--hybrid", action="store_true")
        if name == "ask":
            cmd.add_argument("--photo", type=Path)
            cmd.add_argument("--lexical", action="store_true")
    return parser.parse_args()


async def main():
    args = parse_args()
    if args.command == "report":
        data = report_data(args.file)
        path = args.ratings or args.file.with_name(args.file.stem + "-ratings.json")
        if not args.ratings and not path.exists():
            write_report(data, path)
        print(path)
        print_metrics(summarize(data["rows"], read_grades(data, path)))
        return
    if args.command == "traces" and args.system == "baseline":
        cases = load_baseline(args.ids)
        ocr = OCR() if any(q.photo or q.context_photo for q in cases.values()) else None
        print(await run_cases(Baseline(DATA.parent, ocr), None, cases))
        return
    online = args.command in ("ask", "traces")
    hybrid = (
        args.command == "index" or getattr(args, "hybrid", False) or (online and not args.lexical)
    )
    async with create_app(online=online, hybrid=hybrid) as app:
        if args.command == "index":
            added = await app.vectors.build()
            print(
                f"Добавлено {added}, всего {len(app.retriever.chunks)}. Стоимость, ₽ {total_cost(app.polza.calls)}"
            )
            return
        if hybrid and not app.vectors.ready():
            raise ValueError("Сначала выполни python -m app.main index")
        if online:
            agent = Agent(app.polza, app.retriever, app.retriever.documents)
        if args.command == "traces":
            cases = load_cases()
            if args.ids:
                if set(args.ids) - set(cases):
                    raise ValueError("Доступны только ID из dune_traces.json")
                cases = {k: cases[k] for k in args.ids}
            print(await run_cases(agent, app, cases))
            return
        scope = (
            Scope(edition=args.edition, expansions=args.expansions, players=args.players)
            if args.edition
            else None
        )
        if args.command == "symbols":
            for item in app.retriever.components(args.query, scope):
                print(item.name, "—", item.meaning, item.source_ids)
        elif args.command == "search":
            for rule in await app.retriever.rules(args.query, scope):
                print(f"{rule.citation_id} · {rule.document}, с. {rule.page}\n{rule.text}\n")
        else:
            reply = await agent.ask(
                Question(args.query, scope, photo=args.photo.read_bytes() if args.photo else None)
            )
            print(reply.text)
            for citation in reply.citations:
                url = (ROOT.parent / citation["file"]).as_uri()
                print(
                    f"{citation['document']}, с. {citation['page']} {url}#page={citation['page']}"
                )
            if reply.action == "error":
                raise SystemExit(reply.reason)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (ValueError, ProviderError, OSError) as exc:
        raise SystemExit(str(exc))
