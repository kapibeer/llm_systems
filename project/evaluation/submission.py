"""Воспроизвести итог КТ4 по сохранённым ответам без API и доступа к боту."""

import argparse
import csv
import hashlib
import io
import json

from evaluation.calibrate import agent_agreement
from evaluation.dashboard import attempt_paths, quantile
from evaluation.dataset import CANARY, CONTROL, visible_rows
from evaluation.judge import PROMPT, messages, print_metrics, reference_pages, select, summarize
from evaluation.report import author_scores, author_totals, read_grades, report_data
from infrastructure.config.settings import DATA, ROOT
from usecases.agent import PHOTO_GUIDANCE
from usecases.agent import PROMPT as AGENT_PROMPT
from usecases.rag import PROMPT_V13, RAG_PROMPT, TextRag

RUNS = ROOT / "evaluation/runs/kt4"


def check_files(meta):
    files = {ROOT / "uv.lock": meta["lock_sha256"], DATA / "catalog.json": meta["catalog_sha256"]}
    files.update({DATA / key: digest for key, digest in meta["corpus_sha256"].items()})
    for path, digest in files.items():
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError("Недопустимый путь к файлу базы")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Файл изменился после прогона {path.name}")

    expected = PROMPT_V13 if meta.get("agent_version") == 13 else AGENT_PROMPT
    if meta.get("agent_version") in (14, 15):
        expected = (ROOT / "usecases/agent_prompt_v14.txt").read_text()
    if meta.get("system") == "text-rag":
        expected = TextRag.prompt
    elif meta.get("system") == "rag":
        expected = RAG_PROMPT
    elif meta.get("agent_version") == 14 and meta.get("prompt") == expected + "\n" + PHOTO_GUIDANCE:
        # В первом эксперименте с фото инструкция была частью общего промпта.
        expected += "\n" + PHOTO_GUIDANCE
    if "prompt" in meta and expected != meta["prompt"]:
        raise ValueError("Промпт агента изменился после прогона")
    if meta.get("agent_version") in (15, 16) and meta.get("photo_guidance") != PHOTO_GUIDANCE:
        raise ValueError("Инструкция для фото изменилась после прогона")


def checked_run(path, ids, reference=None):
    data = report_data(path)
    rows = {r["id"]: r for r in data["rows"]}
    if rows.keys() != set(ids) or data["total"] != len(ids):
        raise ValueError(f"Неполный прогон {path}")
    if reference:
        for key in ("input_policy", "dataset_sha256"):
            if data[key] != reference[key]:
                raise ValueError(f"Разные условия {key}")
        original = {r["id"]: r for r in reference["rows"]}
        for key, row in rows.items():
            first = original[key]
            if (row["result"]["input"], row["photos"]) != (
                first["result"]["input"],
                first["photos"],
            ):
                raise ValueError(f"Изменились входные данные {key}")
    run = json.loads(path.read_text())
    check_files(run["metadata"])
    history = run["metadata"].get("attempt_history")
    if history:
        latest = {}
        for original in attempt_paths(path):
            latest.update(json.loads(original.read_text())["results"])
        if latest != run["results"]:
            raise ValueError(f"Результат не совпадает с последними попытками в {path}")
    return data


def checked_judge(data, path, pages):
    meta = json.loads(path.read_text())["metadata"]
    grades = read_grades(data, path)
    inputs = {r["id"]: messages(r, pages) for r in select(data)}
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    if (
        meta["prompt"] != PROMPT
        or digest != meta["inputs_sha256"]
        or grades.keys() != inputs.keys()
    ):
        raise ValueError(f"Проверьте входные данные судьи в {path}")
    if any(v.get("M01") is None for v in grades.values()):
        raise ValueError(f"Не все ответы оценены в {path}")
    return grades, (meta["model"], meta["temperature"], meta["prompt"])


def scores_csv(rows, votes, judge):
    if votes.keys() != {r["id"] for r in rows}:
        raise ValueError("Для каждого вопроса нужна оценка автора")
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "id",
            "score",
            "game",
            "question",
            "response",
            "expected_action",
            "action",
            "judge_M01",
            "strict_M01",
            "M02",
            "M04",
            "strict_M05",
            "M06",
            "expected_response",
            "judge_comment",
            "history",
            "context_photo",
            "photo",
            "source",
            "cited_pages",
            "trace_id",
        ]
    )
    for row in sorted(rows, key=lambda r: r["id"]):
        key, metrics, result = row["id"], row["metrics"], row["result"]
        ref = row["ref"]
        strict = {m: votes[key] if v is None else v for m, v in metrics.items()}
        pages = [f"{s['title']}, с. {s['page']}" for s in result["sources"]]
        writer.writerow(
            [
                key,
                votes[key],
                ref["Game"],
                result["input"]["text"],
                result["text"],
                ref["Expected_action"],
                result["action"],
                judge.get(key, {}).get("M01"),
                strict.get("M01"),
                # В архивном scores.csv КТ4 M02 считали по фактическим ответам.
                metrics.get("M02_answered"),
                metrics["M04"],
                strict.get("M05"),
                metrics.get("M06"),
                ref["Expected_response"],
                judge.get(key, {}).get("comment", ""),
                result["input"]["history"],
                ref["Context_image_paths"],
                ref["Image_paths"],
                ref["Source"],
                " · ".join(pages),
                result["telemetry"]["trace_id"],
            ]
        )
    return output.getvalue()


def line(label, rows, grades):
    metrics = summarize(rows, grades)
    cells = []
    for key in ("M01", "M02", "M04", "M06"):
        m = metrics[key]
        cells.append(f"{key} {m['correct']}/{m['total']}" if m["total"] else f"{key} —")
    p95 = quantile([r["result"]["elapsed_ms"] for r in rows], 0.95)
    print(label, *cells, f"P95 {p95 / 1000:.3f} с", sep=" · ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", action="store_true", help="Обновить scores.csv")
    args = parser.parse_args()
    ids = visible_rows()
    for path in DATA.glob("*/documents.json"):
        for doc in json.loads(path.read_text()):
            pdf = (ROOT.parent / doc["file"]).resolve()
            if (
                not pdf.is_relative_to(ROOT.parent / "games_rules")
                or hashlib.sha256(pdf.read_bytes()).hexdigest() != doc["sha256"]
            ):
                raise ValueError(f"Проверьте PDF {doc['id']}")
    agent = checked_run(RUNS / "agent.json", ids)
    baseline = checked_run(RUNS / "baseline.json", ids, agent)
    pages = reference_pages()
    judge_path = RUNS / "agent-judge-all.json"
    ratings = RUNS / "agent-ratings.json"
    votes = author_scores(agent, ratings)
    judge, settings = checked_judge(agent, judge_path, pages)
    base_judge, base_settings = checked_judge(baseline, RUNS / "baseline-judge-all.json", pages)
    if base_settings != settings:
        raise ValueError("Судьи различаются")
    rows = agent["rows"]
    csv_text = scores_csv(rows, votes, judge)
    print("Итог автора")
    for name, (correct, n) in author_totals(rows, votes).items():
        print(f"{name} · {correct}/{n} ({100 * correct / n:.2f} %)")
    print("Ошибки", ", ".join(sorted(k for k, v in votes.items() if not v)))
    agreement = agent_agreement(agent, ratings, judge_path)
    print(f"Совпали с судьёй {agreement['matches']}/{agreement['n']}")
    print("По исходным критериям с проверкой действия")
    human = read_grades(agent, ratings)
    print_metrics(summarize(rows, human))
    print("Baseline с тем же судьёй и отдельной проверкой отказа")
    print_metrics(
        summarize(
            baseline["rows"], base_judge | read_grades(baseline, RUNS / "baseline-ratings.json")
        )
    )
    print("Canary по исходным критериям с ручной оценкой")
    canary = summarize([r for r in rows if r["id"] in CANARY], human)
    print_metrics({k: canary[k] for k in ("M01", "M05")})
    print("Сравнение по одному судье")
    for name, data, grades in [("BM25", baseline, base_judge), ("Агент", agent, judge)]:
        line(name, data["rows"], grades)
        line(name + " canary", [r for r in data["rows"] if r["id"] in CANARY], grades)
    line("Контроль 1", [r for r in rows if r["id"] in CONTROL], judge)
    for n in (2, 3):
        folder = RUNS / f"control_{n}"
        repeat = checked_run(folder / "agent.json", CONTROL, agent)
        grades, config = checked_judge(repeat, folder / "agent-judge-all.json", pages)
        if config != settings:
            raise ValueError("В повторе другой судья")
        line(f"Контроль {n}", repeat["rows"], grades)
        other = checked_run(RUNS / f"baseline-{n}.json", ids, baseline)
        fields = ("action", "text", "citations", "component_ids", "reason")
        answers = {r["id"]: r["result"] for r in baseline["rows"]}
        if any(r["result"][f] != answers[r["id"]][f] for r in other["rows"] for f in fields):
            raise ValueError(f"Ответы baseline в повторе {n} отличаются")
    output = RUNS / "scores.csv"
    if args.export:
        output.write_text(csv_text, encoding="utf-8")
    elif output.read_text(encoding="utf-8") != csv_text:
        raise ValueError("Итоговые оценки отличаются от scores.csv")
    print("Проверены вопросы, фото, база, промпт, прогоны, повторы и оценки.")


if __name__ == "__main__":
    main()
