"""Where each piece of evidence comes from: physical roots per reading, split groups, and copies across groups."""
import re
from collections import defaultdict

import numpy as np

from data.release import Release

EARLY = 4  # operations that form a tool's early reference


def split_groups(dataset):
    """{tool: physical group}. Everything that shares a group must stay on one side of every split."""
    return {u: r["physical_group"] for u, r in Release().read(f"{dataset}/physical-context.json").items()}


def crossing(records):
    """Hashes seen in more than one group. records: (hash, group, name)."""
    seen = defaultdict(list)
    for digest, group, name in records:
        seen[digest].append((group, name))
    return {h: sorted(v) for h, v in seen.items() if len({g for g, _ in v}) > 1}


def check_roles(fit, monitor, validation, test, group):
    """Raise if any two roles share a tool, an alias or another tool of the same physical group."""
    roles = dict(fit=fit, monitor=monitor, validation=validation, test=test)
    owner = {}
    for role, tools in roles.items():
        for u in tools:
            if u not in group:
                raise ValueError(f"unknown tool {u!r}")
            if owner.setdefault(group[u], role) != role:
                raise ValueError(f"group {group[u]} is in both {owner[group[u]]} and {role}")


def sources(events, chip_photos=()):
    """Physical roots of everything readable at each event of one tool, as {event_id: {reading: [roots]}}.

    chip_photos: run/block ids whose chip photo exists; those feed the maintenance text only. A photo is released by
    its own inspection event, so a pass-end text can use earlier passes only. Workpiece images are not a source: their
    type changes with life stage in every tool (docs/progress/step-01.md), so they are kept out of all inputs.
    """
    chip_photos, released, out, waiting = set(chip_photos), [], {}, {}
    for e in events:
        rid, now = e["event_id"].rsplit("/", 1)[0], {}
        if e["kind"] == "pass_end":
            if e["source_id"]:
                force = f"force:{e['source_hash']}"
                now = dict(force=[force], descriptors=[force], text_force=[force], text_clock=[f"clock:{e['tool']}"])
                if released:
                    early = [r for op, r in released if op <= EARLY]
                    now["text_chips"] = [f"chip:{r}" for r in dict.fromkeys(early + [released[-1][1]])]
            waiting[rid] = e["operation"]
        else:
            now = dict(image=[f"photo:{e['source_hash']}"])
            if rid in chip_photos and rid in waiting:
                released.append((waiting.pop(rid), rid))
        out[e["event_id"]] = now
    return out


def independent(readings):
    """Physical roots that carry evidence. The clock is exposure, already known to the model, so it does not count."""
    return {r for roots in readings.values() for r in roots if not r.startswith("clock:")}


def chips_only(photo_statistics):
    """The text generator's seven photo statistics with the three workpiece values removed, so it writes no such sentence."""
    out = np.array(photo_statistics, float)
    out[..., 4:] = np.nan
    return out


def check_text(text):
    """Raise if a generated report names an outcome, a tool or the workpiece surface."""
    found = re.search(r"wear|\brul\b|remaining|endpoint|dull|failure|label|workpiece surface|\bT\d+\b|R\d+B\d", text, re.I)
    if found:
        raise ValueError(f"forbidden term {found[0]!r} in report: {text}")
    return text
