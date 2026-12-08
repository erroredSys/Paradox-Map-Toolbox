"""Update all References: when a state is split, find the mod's script references to it and add
the new states there.

The rewrite works on the text itself (not parse -> dump), so comments, formatting and everything
that isn't a reference to a split state stay exactly as they were. What counts as a reference
(see the HoI4 wiki's Effect / Conditions pages):

* scope        123 = { ... }                         the block is repeated for each new state
                                                     (wrapped in AND = { } inside triggers)
* effects      transfer_state = 123, add_state_core = 123, add_state_claim, remove_state_core,
               remove_state_claim, set_state_owner, set_state_controller
                                                     the line is repeated for each new state
* triggers     owns_state = 123, controls_state, has_full_control_of_state
                                                     AND = { owns_state = 123 owns_state = 900 }
* equality     state = 123 inside a limit / trigger / available / allowed...
                                                     OR = { state = 123 state = 900 }
* lists        prioritize = { 123 } / states = { } / targets = { } and the state = 123 lines of
               highlight_state_targets               the new IDs are added next to the old one

Single-state fields (damage_units' state, border wars, entities, railways...) are left alone, because the original keeps its ID; they are listed as a warning instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

# ---- What can be updated (the picker in the split options) ------------------------------------

KINDS = {
    "scope": ("State scope blocks", "123 = { ... } is repeated for each new state, so its effects run in every "
              "new state (add_building_construction then builds in each one!). Inside triggers the copies are "
              "wrapped in AND = { }."),
    "effects": ("Ownership effects", "transfer_state, add_state_core, add_state_claim, remove_state_core, "
                "remove_state_claim, set_state_owner, set_state_controller = 123: repeated for each new state."),
    "triggers": ("Ownership triggers", "owns_state, controls_state, has_full_control_of_state = 123: become "
                 "AND = { ... } over the original and the new states."),
    "equality": ("State checks", "state = 123 inside limits and triggers: becomes OR = { state = 123 state = 900 }."),
    "lists": ("State lists", "prioritize / states / targets = { 123 } and highlight_state_targets: the new IDs "
              "are added next to the old one."),
}
WHERE = {
    "focus": ("National focus trees", ("common/national_focus",)),
    "events": ("Events", ("events",)),
    "decisions": ("Decisions", ("common/decisions",)),
    "scripted_effects": ("Scripted effects", ("common/scripted_effects",)),
    "scripted_triggers": ("Scripted triggers", ("common/scripted_triggers",)),
    "on_actions": ("On actions", ("common/on_actions",)),
    "ideas": ("Ideas and national spirits", ("common/ideas",)),
    "history": ("Country history", ("history/countries",)),
    "ai": ("AI strategies", ("common/ai_strategy", "common/ai_strategy_plans")),
    "other": ("Everything else in common/ and history/", ("common", "history")),
}
ALL_OPTIONS = tuple(KINDS) + tuple(WHERE)
# Never scanned: export writes these itself, or they hold no state references in script form.
SKIP_DIRS = ("history/states", "history/units", "map", "gfx", "interface", "localisation", "sound", "music",
             "portraits", "tutorial", "tests", "documentation", "dlc")

EFFECT_KEYS = {"transfer_state", "add_state_core", "add_state_claim", "remove_state_core", "remove_state_claim",
               "set_state_owner", "set_state_controller"}
TRIGGER_KEYS = {"owns_state", "controls_state", "has_full_control_of_state"}
LIST_KEYS = {"prioritize", "states", "targets"}
LIST_STATE_PARENTS = {"highlight_state_targets"}
# Blocks whose contents are triggers (everything inside them is too).
TRIGGER_CONTEXT = {
    "limit", "trigger", "available", "allowed", "visible", "bypass", "cancel", "cancel_trigger", "remove_trigger",
    "target_trigger", "target_root_trigger", "allowed_civil_war", "allowed_to_remove", "ai_will_do", "ai_chance",
    "mean_time_to_happen", "custom_trigger_tooltip", "activation", "can_be_used", "is_valid", "cancel_if_invalid_trigger",
    "visible_trigger", "available_trigger", "potential", "on_map_area_trigger", "complete_trigger",
}
# Left alone but listed (capital / set_capital aren't: the original state keeps its ID).
SINGLE_FIELDS = {"start_state", "target_state", "state"}
# Blocks whose numeric keys are weights, not states.
WEIGHT_BLOCKS = {"random_list"}
SCRIPTED_TRIGGER_DIRS = ("common/scripted_triggers",)

_TOKEN = re.compile(r'#[^\n]*|"(?:[^"\\]|\\.)*"|[{}]|[<>!?]?=|[<>]|[^\s={}#"<>!?]+')
_INT = re.compile(r"\d+$")


@dataclass
class Tok:
    text: str
    start: int
    end: int


@dataclass
class Node:
    """key op value, or a bare value (key None) in a list. Block values have children."""
    key: Tok | None
    op: str
    value: Tok | None             # a word/string value
    children: list[Node] | None   # a block value
    start: int                    # span of the whole statement
    end: int
    open: int = 0                 # positions of the block's braces
    close: int = 0


def _tokens(text: str) -> list[Tok]:
    return [Tok(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(text) if not m.group().startswith("#")]


def _parse(text: str) -> list[Node]:
    toks = _tokens(text)
    pos = 0

    def block(depth: int) -> list[Node]:
        nonlocal pos
        out: list[Node] = []
        while pos < len(toks):
            t = toks[pos]
            if t.text == "}":
                if depth == 0:  # stray closing brace: skip it
                    pos += 1
                    continue
                return out
            if t.text == "{":  # anonymous block in a list
                pos += 1
                kids = block(depth + 1)
                close = toks[pos].start if pos < len(toks) else len(text)
                pos += 1
                out.append(Node(None, "", None, kids, t.start, close + 1, t.start, close))
                continue
            if pos + 1 < len(toks) and toks[pos + 1].text in ("=", "<", ">", "<=", ">=", "!=", "?="):
                op = toks[pos + 1].text
                pos += 2
                if pos >= len(toks):
                    break
                v = toks[pos]
                if v.text == "{":
                    pos += 1
                    kids = block(depth + 1)
                    close = toks[pos].start if pos < len(toks) else len(text)
                    pos += 1
                    out.append(Node(t, op, None, kids, t.start, close + 1, v.start, close))
                else:
                    pos += 1
                    out.append(Node(t, op, v, None, t.start, v.end))
                continue
            pos += 1
            out.append(Node(None, "", t, None, t.start, t.end))
        return out

    return block(0)


# ---- Rewriting -----------------------------------------------------------------------------

@dataclass
class FileUpdate:
    text: str
    counts: dict[str, int] = field(default_factory=dict)          # kind -> references updated
    left_alone: list[str] = field(default_factory=list)            # "line N: key = 123"


def _indent(text: str, pos: int) -> str:
    line_start = text.rfind("\n", 0, pos) + 1
    head = text[line_start:pos]
    return head if not head.strip() else re.match(r"\s*", head).group()


def _inline(text: str, start: int, end: int) -> bool:
    """Whether the statement shares its line with other script (then copies go on the same line)."""
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    after = text[end: len(text) if line_end < 0 else line_end].split("#", 1)[0]
    return bool(text[line_start:start].strip() or after.strip())


def rewrite_text(text: str, targets: dict[int, list[int]], kinds: set[str] | dict[int, dict[str, list[int]]],
                 trigger_root: bool = False) -> FileUpdate:
    """Rewrite one script file. `targets`: old state -> new states to add. `kinds` is the set of
    reference kinds to update, or per old state {kind: new states} when the choices differ per split."""
    nodes = _parse(text)
    res = FileUpdate(text)

    def new_ids(old: int, kind: str) -> list[int]:
        if isinstance(kinds, dict):
            return kinds.get(old, {}).get(kind, [])
        return targets.get(old, []) if kind in kinds else []

    def count(kind: str) -> None:
        res.counts[kind] = res.counts.get(kind, 0) + 1

    def line_of(pos: int) -> int:
        return text.count("\n", 0, pos) + 1

    def render(node: Node, in_trigger: bool, parent: str) -> str:
        key = node.key.text if node.key is not None else None
        low = key.lower() if key else ""
        if node.children is None:
            body = text[node.start:node.end]
            if node.value is None or not _INT.match(node.value.text) or node.op not in ("=", "?="):
                if key is None and node.value is not None and _INT.match(node.value.text) and parent in LIST_KEYS:
                    old = int(node.value.text)
                    add = new_ids(old, "lists")
                    if add:
                        count("lists")
                        return body + "".join(f" {n}" for n in add)
                return body
            old = int(node.value.text)
            if old not in targets:
                return body
            ind = _indent(text, node.start)
            sep = " " if _inline(text, node.start, node.end) else "\n" + ind
            if low in EFFECT_KEYS and not in_trigger:
                add = new_ids(old, "effects")
                if add:
                    count("effects")
                    return body + "".join(f"{sep}{key} = {n}" for n in add)
                return body
            if low in TRIGGER_KEYS:
                add = new_ids(old, "triggers")
                if add:
                    count("triggers")
                    return f"AND = {{ {body} " + " ".join(f"{key} = {n}" for n in add) + " }"
                return body
            if low == "state" and parent in LIST_STATE_PARENTS:
                add = new_ids(old, "lists")
                if add:
                    count("lists")
                    return body + "".join(f"{sep}{key} = {n}" for n in add)
                return body
            if low == "state" and in_trigger:
                add = new_ids(old, "equality")
                if add:
                    count("equality")
                    return f"OR = {{ {body} " + " ".join(f"state = {n}" for n in add) + " }"
                return body
            if low in SINGLE_FIELDS or low in EFFECT_KEYS:
                res.left_alone.append(f"line {line_of(node.start)}: {key} = {old}")
            return body
        # A block: rewrite its children, keep everything between them as it is.
        child_trigger = in_trigger or low in TRIGGER_CONTEXT
        parts = [text[node.start:node.open + 1]]
        last = node.open + 1
        for child in node.children:
            parts.append(text[last:child.start])
            parts.append(render(child, child_trigger, low))
            last = child.end
        parts.append(text[last:node.end])
        body = "".join(parts)
        if (key is not None and _INT.match(key) and node.op == "=" and int(key) in targets
                and parent not in WEIGHT_BLOCKS):
            old = int(key)
            add = new_ids(old, "scope")
            if add:
                count("scope")
                ind = _indent(text, node.start)
                copies = [body] + [str(n) + body[len(key):] for n in add]
                if _inline(text, node.start, node.end) and "\n" not in body:
                    return ("AND = { " + " ".join(copies) + " }") if in_trigger else " ".join(copies)
                if in_trigger:
                    return "AND = {\n" + "".join(f"{ind}\t{c}\n" for c in copies) + f"{ind}}}"
                return f"\n{ind}".join(copies)
        return body

    parts, last = [], 0
    for node in nodes:
        parts.append(text[last:node.start])
        parts.append(render(node, trigger_root, ""))
        last = node.end
    parts.append(text[last:])
    res.text = "".join(parts)
    return res


# ---- Scanning a mod -----------------------------------------------------------------------

def where_of(rel: str) -> str:
    """The WHERE option a mod file belongs to (the most specific folder wins)."""
    rel = rel.replace("\\", "/").lower()
    for key, (_, folders) in WHERE.items():
        if key != "other" and any(rel.startswith(f + "/") for f in folders):
            return key
    return "other"


def mod_script_files(mod_root: Path) -> list[tuple[str, Path]]:
    out = []
    for path in sorted(mod_root.rglob("*.txt")):
        rel = path.relative_to(mod_root).as_posix()
        low = rel.lower()
        if "/" not in low or any(low == d or low.startswith(d + "/") for d in SKIP_DIRS):
            continue
        if not (low.startswith("common/") or low.startswith("history/") or low.startswith("events/")):
            continue
        out.append((rel, path))
    return out


@dataclass
class ReferenceReport:
    files: dict[str, str] = field(default_factory=dict)    # relative path -> new text
    counts: dict[str, int] = field(default_factory=dict)   # kind -> references updated
    left_alone: list[str] = field(default_factory=list)


def split_targets(states: dict, orig_states: dict) -> dict[int, dict[int, tuple[str, ...]]]:
    """old state -> {new state: its Update all References options}, for split-off states that asked."""
    out: dict[int, dict[int, tuple[str, ...]]] = {}
    for sid, st in states.items():
        opts = tuple(getattr(st, "ref_update", ()) or ())
        if sid in orig_states or not opts or st.source_id is None or st.source_id not in orig_states:
            continue
        out.setdefault(int(st.source_id), {})[int(sid)] = opts
    return out


def _read(path: Path) -> tuple[str, bool]:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig"), raw.startswith(b"\xef\xbb\xbf")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace"), False


def update_references(mod_root: Path, splits: dict[int, dict[int, tuple[str, ...]]]) -> ReferenceReport:
    """Rewrite every mod script file that refers to a split state. Nothing is written here."""
    report = ReferenceReport()
    if not splits:
        return report
    targets = {old: sorted(new) for old, new in splits.items()}
    pattern = re.compile(r"(?<![\w.])(" + "|".join(str(o) for o in sorted(targets)) + r")(?![\w.])")
    for rel, path in mod_script_files(mod_root):
        try:
            text, _ = _read(path)
        except OSError:
            continue
        if not pattern.search(text):
            continue
        where = where_of(rel)
        per_old = {old: {kind: [n for n in sorted(new) if kind in new[n] and where in new[n]] for kind in KINDS}
                   for old, new in splits.items()}
        trigger_root = any(rel.lower().startswith(d + "/") for d in SCRIPTED_TRIGGER_DIRS)
        upd = rewrite_text(text, targets, per_old, trigger_root)
        for k, v in upd.counts.items():
            report.counts[k] = report.counts.get(k, 0) + v
        report.left_alone += [f"{rel} {item}" for item in upd.left_alone]
        if upd.text != text:
            report.files[rel] = upd.text
    return report
