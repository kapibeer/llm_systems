import csv
import json
import re
from pathlib import Path

from domain.catalog import GAME_IDS, game_scope
from domain.entities.dialog import Question
from infrastructure.config.settings import ROOT
from infrastructure.pages import prepare_photo
from usecases.conversation import MAX_HISTORY_BYTES, MAX_MESSAGES, Message, Session

DATASET = ROOT.parent / "eval_dataset.csv"
HOLDOUT = ROOT.parent / "eval_holdout.csv"
INPUT_POLICY = "telegram-game-v1"


# Фиксированный срез из исходных 100. Он уже участвовал в общем прогоне.
CONTROL = (
    "025",
    "028",
    "051",
    "059",
    "060",
    "012",
    "031",
    "033",
    "062",
    "065",
    "076",
    "077",
    "078",
    "085",
    "086",
    "042",
    "046",
    "091",
    "094",
    "099",
)
CANARY = (
    "002",
    "003",
    "005",
    "026",
    "053",
    "009",
    "011",
    "013",
    "034",
    "071",
    "014",
    "015",
    "039",
    "075",
    "082",
    "043",
    "045",
    "047",
    "092",
    "098",
)


def dataset_path(split):
    if split in ("visible", "control"):
        return DATASET
    if split == "holdout":
        if not HOLDOUT.is_file():
            raise ValueError("Новая выборка ещё не утверждена. Черновик в HOLDOUT.md")
        return HOLDOUT
    raise ValueError("Неизвестная выборка")


def rows_for(split="visible", ids=None):
    if split == "control":
        if ids is not None and not set(ids) <= set(CONTROL):
            raise ValueError("Вопрос вне контрольной выборки")
        ids = CONTROL if ids is None else ids
    if split == "holdout":
        rows = visible_rows(dataset_path(split), split=split)
        if set(rows) != {f"H{i:02}" for i in range(1, 21)}:
            raise ValueError("Ожидаются 20 отдельных вопросов H01–H20")
        previous = visible_rows()
        old = {(r["Game"], r["Conversation_history"], r["Query"]) for r in previous.values()}
        if any((r["Game"], r["Conversation_history"], r["Query"]) in old for r in rows.values()):
            raise ValueError("В новой выборке есть вопрос из открытого набора")
        if ids is not None and (len(ids) != len(set(ids)) or not set(ids) <= rows.keys()):
            raise ValueError("Неверные ID независимой выборки")
        return rows if ids is None else {i: rows[i] for i in ids}
    return visible_rows(dataset_path(split), ids=ids)


def allowed_actions(row):
    target = row["Expected_action"]
    if "Allowed_actions" not in row:  # Архивные CSV до появления альтернатив.
        return [target]
    actions = json.loads(row["Allowed_actions"])
    if actions == [target]:
        return actions
    if (
        target != "clarify"
        or actions not in (["clarify", "answer"], ["answer", "clarify"])
        or not all(
            row.get(k, "").strip() for k in ("Answer_criteria", "Clarification_criteria", "Source")
        )
    ):
        raise ValueError(f"Проверьте допустимые действия и критерии для {row['Id']}")
    return actions


def visible_rows(dataset: Path = DATASET, ids=None, *, split="visible") -> dict:
    rows = {}
    with dataset.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["Id"]
            if row["Split"] != split or (ids is not None and key not in ids):
                continue
            if (
                not key
                or key in rows
                or row["Expected_action"] not in {"answer", "clarify", "refuse"}
            ):
                raise ValueError(f"Недопустимый сценарий {key}")
            allowed_actions(row)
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
        raise ValueError("Нужны уникальные ID выборки")
    return rows if ids is None else {key: rows[key] for key in ids}


def photo_path(value: str) -> Path:
    path = (ROOT.parent / value).resolve()
    if not path.is_relative_to((ROOT.parent / "photo").resolve()):
        raise ValueError("Некорректный путь к фото")
    return path


def question(row):
    """Вход из чата. Редакцию могут задать только слова игрока."""

    def photo(field):
        return prepare_photo(photo_path(row[field]).read_bytes()) if row[field] else None

    game = row["Game"]
    text = row["Query"]
    history = re.sub(r"\[Изображение: [^\]]+\]", "[фото]", row["Conversation_history"])
    current, previous = photo("Image_paths"), photo("Context_image_paths")
    if game not in GAME_IDS:
        return Question(
            text,
            None,
            history=history,
            photo=current,
            unsupported_edition=game or None,
            game=game,
            context_photo=previous,
        )
    session = Session(scope=game_scope(GAME_IDS[game]))
    for i, line in enumerate(history.splitlines()):
        role, _, message = line.partition(": ")
        if role == "Пользователь":
            session.question(message, None, None)
        session.messages.append(Message(role=role, text=message, turn=str(i // 2)))
    while len(session.messages) > MAX_MESSAGES or session.budget > MAX_HISTORY_BYTES:
        del session.messages[:2]
    return session.question(text, current, previous)


def load_baseline(ids=None, *, split="visible"):
    return {key: question(row) for key, row in rows_for(split, ids).items()}


def load_agent(ids=None, *, split="visible"):
    return load_baseline(ids, split=split)
