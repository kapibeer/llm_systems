"""Общий каталог игр, редакций и совместимых дополнений."""

import json
import re
from functools import lru_cache
from pathlib import Path

import snowballstemmer

from domain.entities.search import Scope

CATALOG_FILE = Path(__file__).resolve().parents[1] / "data" / "catalog.json"
CATALOG = json.loads(CATALOG_FILE.read_text())
GAMES = {key: game["title"] for key, game in CATALOG.items()}
GAME_IDS = {name: key for key, name in GAMES.items()}
EDITIONS = {
    key: (family, edition["title"])
    for family, game in CATALOG.items()
    for key, edition in game["editions"].items()
}
ADDONS = {
    key: (family, addon["title"])
    for family, game in CATALOG.items()
    for key, addon in game.get("expansions", {}).items()
}
_STEMMER = snowballstemmer.stemmer("russian")


def family_for(code: str) -> str:
    if code in EDITIONS:
        return EDITIONS[code][0]
    family = code.removeprefix("game:")
    if family in GAMES:
        return family
    raise ValueError("Неизвестная игра или редакция")


def game_scope(family: str) -> Scope:
    versions = CATALOG[family]["editions"]
    if len(versions) == 1:
        return Scope(edition=next(iter(versions)))
    # Название семейства может совпадать с ID одной из редакций.
    return Scope(edition=f"game:{family}" if family in EDITIONS else family)


def editions_for(code: str) -> set[str]:
    if code in EDITIONS:
        return {code}
    return set(CATALOG[family_for(code)]["editions"])


def expansions(code: str) -> dict[str, str]:
    versions = editions_for(code)
    return {
        key: addon["title"]
        for key, addon in CATALOG[family_for(code)].get("expansions", {}).items()
        if "editions" not in addon or not versions.isdisjoint(addon["editions"])
    }


def component_prefix(scope: Scope) -> str:
    family = family_for(scope.edition)
    game = CATALOG[family]
    for key in scope.expansions or ():
        addon = game["expansions"][key]
        if "component_prefix" in addon:
            return addon["component_prefix"]
    return game["editions"].get(scope.edition, {}).get("component_prefix", family)


def scope_title(scope: Scope) -> str:
    if scope.only_addon:
        return ADDONS[scope.only_addon][1]
    code = scope.edition
    title = EDITIONS[code][1] if code in EDITIONS else GAMES[family_for(code)]
    return " + ".join([title, *(ADDONS[x][1] for x in scope.expansions or ())])


def parse_scope(game: str, edition: str) -> Scope | None:
    family = GAME_IDS.get(game)
    if not family:
        return None
    if not edition:
        return game_scope(family)
    base, *extra = edition.replace(" — ", " + ").split(" + ")
    for code, details in CATALOG[family]["editions"].items():
        title = details["title"]
        choices = {v: k for k, v in expansions(code).items()}
        if base == title and all(x in choices for x in extra):
            return Scope(edition=code, expansions=tuple(choices[x] for x in extra) or None)
        if not extra and base.startswith(title + ": ") and base[len(title) + 2 :] in choices:
            return Scope(edition=code, expansions=(choices[base[len(title) + 2 :]],))
        if not extra and base in choices:
            addon = choices[base]
            return Scope(edition=code, expansions=(addon,), only_addon=addon)
    return None


def _words(text):
    return tuple(_STEMMER.stemWord(w) for w in re.findall(r"[а-яёa-z0-9]+", text.casefold()))


@lru_cache
def _edition_names(family):
    title = _words(GAMES[family])
    names = {}
    replies = {}
    for code, item in CATALOG[family]["editions"].items():
        for name in (item["title"], code, *item.get("aliases", [])):
            words = _words(name)
            if words != title:
                names[words] = code
            else:
                replies[words] = code
        for name in item.get("short_aliases", []):
            replies[_words(name)] = code
    return sorted(names.items(), key=lambda pair: -len(pair[0])), replies


def resolve_edition(scope: Scope, text: str, *, after_clarification=False) -> Scope:
    """Выбираем только однозначно названную редакцию из каталога текущей игры."""
    family = family_for(scope.edition)
    if len(CATALOG[family]["editions"]) == 1 or scope.only_addon:
        return scope
    words = _words(text)
    names, replies = _edition_names(family)
    matches = {replies[words]} if after_clarification and words in replies else set()
    i = 0
    while i < len(words):
        for name, code in names:
            if words[i : i + len(name)] == name:
                if not i or words[i - 1] not in {"без", "не"}:
                    matches.add(code)
                i += len(name)
                break
        else:
            i += 1
    if len(matches) != 1:
        return scope
    code = matches.pop()
    if set(scope.expansions or ()) - expansions(code).keys():
        return scope
    return scope.model_copy(update={"edition": code})
