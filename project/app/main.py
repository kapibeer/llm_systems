import argparse
import asyncio
import json
from pathlib import Path

from app.bootstrap import create_app
from domain.catalog import ADDONS, EDITIONS, GAMES
from domain.entities.dialog import Question
from domain.entities.errors import ProviderError
from domain.entities.search import Scope
from evaluation.dataset import CANARY, load_agent, load_baseline
from evaluation.judge import print_metrics, summarize
from evaluation.report import author_scores, author_totals, merge_grades, report_data, write_report
from evaluation.runner import run_cases, total_cost
from infrastructure.config.settings import DATA, ROOT
from infrastructure.rag.ocr import OCR
from infrastructure.telemetry import configure_export
from usecases.baseline import Baseline
from usecases.rag import HybridRag, TextRag


def parse_args():
    parser = argparse.ArgumentParser(description="Ассистент по правилам настольных игр")
    commands = parser.add_subparsers(dest="command", required=True)
    bot = commands.add_parser("bot", help="Telegram-бот с Redis")
    bot.add_argument("--lexical", action="store_true", help="Без эмбеддингов")
    index = commands.add_parser("index", help="Индексация правил и компонентов в локальном Qdrant")
    index.add_argument("--game", choices=(*GAMES, "all"), required=True)
    replay = commands.add_parser("replay", help="Повторить сохранённые шаги без сети")
    replay.add_argument("file", type=Path)
    replay.add_argument("--ids", nargs="+")
    traces = commands.add_parser("traces", help="Прогон выбранных вопросов")
    traces.add_argument(
        "--system", choices=("agent", "baseline", "rag", "text-rag"), default="agent"
    )
    report = commands.add_parser("report", help="Проверить прогон по JSON без API")
    report.add_argument("file", type=Path)
    report.add_argument("--ratings", type=Path, help="JSON с оценками для пересчёта метрик")
    report.add_argument("--judge", type=Path, help="Оценки M01 судьи для этого прогона")
    report.add_argument(
        "--current-rubric",
        action="store_true",
        help="Применить актуальные критерии к сохранённым ответам",
    )
    selection = traces.add_mutually_exclusive_group()
    selection.add_argument(
        "--canary", action="store_true", help="20 фиксированных открытых вопросов"
    )
    selection.add_argument(
        "--control",
        action="store_true",
        help="Контрольные 20 из 100 открытых вопросов",
    )
    selection.add_argument(
        "--holdout", action="store_true", help="Отдельный утверждённый eval_holdout.csv"
    )
    selection.add_argument("--ids", nargs="+")
    selection.add_argument("--all", action="store_true", help="Все открытые вопросы")
    traces.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    traces.add_argument("--concurrency", type=int, choices=range(1, 4), default=1)
    traces.add_argument(
        "--compact-search",
        action="store_true",
        help="В повторных совпадениях оставлять только ID уже показанного правила",
    )
    traces.add_argument("--lexical", action="store_true", help="Без эмбеддингов")
    for name in ("search", "symbols", "ask"):
        cmd = commands.add_parser(name)
        cmd.add_argument("query")
        cmd.add_argument("--edition", choices=tuple(EDITIONS), required=name != "ask")
        cmd.add_argument("--players", choices=(1, 2, 3, 4, 5, 6), type=int)
        group = cmd.add_mutually_exclusive_group()
        group.add_argument("--expansion", choices=tuple(ADDONS), action="append", dest="expansions")
        group.add_argument("--base-only", action="store_const", const=[], dest="expansions")
        if name in ("search", "symbols"):
            cmd.add_argument("--hybrid", action="store_true")
        if name == "ask":
            cmd.add_argument("--photo", type=Path)
            cmd.add_argument("--lexical", action="store_true")
    args = parser.parse_args()
    if args.command == "traces" and args.compact_search and args.system != "agent":
        traces.error("--compact-search применим только к агенту")
    if (
        args.command == "traces"
        and args.system != "baseline"
        and not (args.ids or args.all or args.canary or args.control or args.holdout)
    ):
        traces.error(
            "Выберите вопросы для агента через --ids, --canary, --control, --holdout или --all"
        )
    return args


async def main():
    args = parse_args()
    if args.command == "bot":
        from app.telegram import run_bot

        await run_bot(args.lexical)
        return
    if args.command == "replay":
        from evaluation.replay import replay

        print("Совпало при повторе:", await replay(args.file, args.ids))
        return
    if args.command == "report":
        data = report_data(args.file, current_rubric=args.current_rubric)
        suffix = (
            "-current-ratings.json"
            if data["rubric_sha256"] != data["dataset_sha256"]
            else "-ratings.json"
        )
        path = args.ratings or args.file.with_name(args.file.stem + suffix)
        if not args.ratings and not path.exists():
            write_report(data, path)
        print(path)
        scores = author_scores(data, path)
        if scores:
            print("Итог автора по проверенным репликам")
            for name, (correct, n) in author_totals(data["rows"], scores).items():
                print(f"{name} · {correct}/{n} ({100 * correct / n:.2f} %)")
            print("По исходным критериям с проверкой действия")
        print_metrics(summarize(data["rows"], merge_grades(data, path, args.judge)))
        return
    if args.command == "traces":
        split = "holdout" if args.holdout else "control" if args.control else "visible"
        ids = CANARY if args.canary else args.ids
        load = load_baseline if args.system == "baseline" else load_agent
        cases = load(ids, split=split)
    if args.command == "traces" and args.system == "baseline":
        configure_export()
        ocr = OCR() if any(q.photo or q.context_photo for q in cases.values()) else None
        system = Baseline(DATA, ocr)
        for _ in range(args.repeat):
            print(await run_cases(system, None, cases, split=split))
        return
    online = args.command in ("ask", "traces")
    hybrid = (
        args.command == "index" or getattr(args, "hybrid", False) or (online and not args.lexical)
    )
    async with create_app(online=online, hybrid=hybrid) as app:
        if args.command == "index":
            for family, index in app.indexes.items():
                if args.game in ("all", family):
                    added = await index.build()
                    symbols = app.symbol_indexes[family]
                    added_symbols = await symbols.build()
                    print(
                        f"{family}: правил +{added} ({len(index.chunks)}), "
                        f"компонентов +{added_symbols} ({len(symbols.chunks)})"
                    )
            if app.client.settings.polza_api_key is not None:
                print("Стоимость, ₽", total_cost(app.client.calls))
            else:
                costs = [c.cost_usd for c in app.client.calls]
                print("Стоимость, $", round(sum(costs), 8) if None not in costs else "нет данных")
            return
        if online:
            agent = app.agent()
        if args.command == "traces":
            agent.compact_search = args.compact_search
            if args.system == "text-rag":
                if any(not db.vectors for db in app.games.values()):
                    raise ValueError("Для текстового RAG нужен гибридный поиск по правилам")
                ocr = OCR() if any(q.photo or q.context_photo for q in cases.values()) else None
                agent = TextRag(app.client, games=app.games, ocr=ocr)
            elif args.system == "rag":
                if any(not db.vectors or not db.symbol_vectors for db in app.games.values()):
                    raise ValueError("Для гибридного RAG нужны оба индекса всех игр")
                agent = HybridRag(app.client, games=app.games)
            configure_export()
            for _ in range(args.repeat):
                path = await run_cases(agent, app, cases, split=split, concurrency=args.concurrency)
                print(path)
                error = json.loads(path.read_text()).get("stopped")
                if error:
                    raise ValueError(f"Провайдер отклонил запрос ({error}). Прогон остановлен.")
            return
        scope = (
            Scope(edition=args.edition, expansions=args.expansions, players=args.players)
            if args.edition
            else None
        )
        if scope:
            backend = app.games[EDITIONS[scope.edition][0]]
            vectors = backend.symbol_vectors if args.command == "symbols" else backend.vectors
            if hybrid and vectors is None:
                print("Нет готового индекса этой игры. Использую BM25.")
        if args.command == "symbols":
            [matches] = await backend.find_components([args.query], scope)
            for item in matches:
                print(item.name, "—", item.meaning, item.source_ids)
        elif args.command == "search":
            for rule in await backend.rules(args.query, scope):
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
