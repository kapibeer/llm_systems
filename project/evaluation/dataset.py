import csv
import json
from pathlib import Path

from domain.entities.dialog import Question
from domain.entities.search import Scope
from infrastructure.config.settings import ROOT
from usecases.baseline import ADDONS, DUNE_BASES

DATASET = ROOT.parent / "eval_dataset.csv"
MANIFEST = ROOT / "evaluation" / "dune_traces.json"


def visible_rows(dataset: Path = DATASET, ids=None) -> dict:
    rows = {}
    with dataset.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["Id"]
            if row["Split"] != "visible" or (ids is not None and key not in ids):
                continue
            if (
                not key
                or key in rows
                or row["Expected_action"] not in {"answer", "clarify", "refuse"}
            ):
                raise ValueError(f"Недопустимый сценарий {key}")
            if row["M06_applicable"] not in {"true", "false"}:
                raise ValueError(f"Не задана применимость M06 для {key}")
            if row["M06_applicable"] == "true":
                ref = json.loads(row["Expected_component_ids"] or "null")
                if (
                    not isinstance(ref, list)
                    or not ref
                    or not all(isinstance(s, str) and s.strip() for s in ref)
                    or not (row["Image_paths"] or row["Context_image_paths"])
                ):
                    raise ValueError(f"Неполная разметка M06 для {key}")
            rows[key] = row
    if not rows or (ids is not None and (len(ids) != len(rows) or set(ids) != set(rows))):
        raise ValueError("Нужны уникальные ID открытой выборки")
    return rows if ids is None else {key: rows[key] for key in ids}


def photo_path(value: str) -> Path:
    path = (ROOT.parent / value).resolve()
    if not path.is_relative_to((ROOT.parent / "photo").resolve()):
        raise ValueError("Некорректный путь к фото")
    return path


def question(row, agent=False):
    scope = unsupported = None
    if agent:
        if row["Game"] != "Дюна: Империя":
            raise ValueError("Агент пока работает только с Дюной")
        edition, *extras = row["Edition"].split(" + ")
        if edition in DUNE_BASES and all(x in ADDONS for x in extras):
            scope = Scope(
                edition=DUNE_BASES[edition], expansions=tuple(ADDONS[x] for x in extras) or None
            )
        else:
            unsupported = row["Edition"] or None
    return Question(
        text=row["Query"],
        game=row["Game"],
        edition=row["Edition"],
        scope=scope,
        history=row["Conversation_history"],
        unsupported_edition=unsupported,
        photo=photo_path(row["Image_paths"]).read_bytes() if row["Image_paths"] else None,
        context_photo=photo_path(row["Context_image_paths"]).read_bytes()
        if row["Context_image_paths"]
        else None,
    )


def load_cases(manifest: Path = MANIFEST):
    spec = json.loads(manifest.read_text())
    if spec["split"] != "visible":
        raise ValueError("Для отладки доступен только открытый набор")
    rows = visible_rows(ROOT.parent / spec["dataset"], spec["ids"])
    return {key: question(row, agent=True) for key, row in rows.items()}


def load_baseline(ids=None):
    return {key: question(row) for key, row in visible_rows(ids=ids).items()}
