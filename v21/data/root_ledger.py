"""Which physical capture every piece of evidence comes from, and what each delivery may be used for (handbook 3, 6.5).

Pure functions on names. A capture is "kind:tool/pass" (force, photo, chip); records without a physical parent
(the clock, the delivery status) have the ancestor "record:...". No value, label or tool number enters the model from here.
"""
from dataclasses import dataclass

PHYSICAL = ("force", "photo", "chip")


@dataclass(frozen=True)
class Record:
    """One delivery: `content` identifies its values, `parents` are captures or other records."""
    key: str
    kind: str        # force, photo, chip, clause
    content: str
    captured: float
    delivered: float
    parents: tuple = ()


def physical(root):
    return root.split(":", 1)[0] in PHYSICAL


def ancestry(records):
    """{record key: frozenset of root captures}. Raises on cycles, unknown parents and parents captured later."""
    by, done = {r.key: r for r in records}, {}
    if len(by) != len(records):
        raise ValueError("record keys must be unique")

    def roots(key, path):
        if key in path:
            raise ValueError(f"circular ancestry at {key}")
        if key not in by:
            if ":" not in key:
                raise ValueError(f"unknown parent {key}")
            return frozenset([key])
        if key not in done:
            r = by[key]
            late = [p for p in r.parents if p in by and by[p].captured > r.delivered]
            if late:
                raise ValueError(f"{key} is delivered before its parent {late[0]} was captured")
            done[key] = frozenset().union(*(roots(p, path | {key}) for p in r.parents)) if r.parents else frozenset([key])
        return done[key]
    return {k: roots(k, frozenset()) for k in by}


def remove(records, lost):
    """Physical outage: drops the lost captures and everything rendered from them."""
    tree, lost = ancestry(records), set(lost)
    return [r for r in records if r.key not in lost and not tree[r.key] & lost]


def deduplicate(records, seen=()):
    """Keeps the first delivery of each content of each root set. `seen`: {(content, roots)} of earlier deliveries."""
    tree, seen, out = ancestry(records), set(seen), []
    for r in records:
        mark = r.content, tree[r.key]
        if mark not in seen:
            seen.add(mark)
            out.append(r)
    return out, seen


@dataclass(frozen=True)
class Decision:
    """What the deliveries of one event may do."""
    direct: tuple       # new physical measurements: update the state once
    readout: tuple      # usable in the forecast, never in the state likelihood
    assimilated: tuple  # physical roots already used
    withheld: tuple     # ancestry unknown or withheld by policy


def consume(records, used, proxy=False):
    """Splits one event's records. `used`: roots already in the state. proxy=True lets a clause stand in for a parent whose
    own recording never arrived; that parent is then used up and its later recording must not update the state again."""
    tree, used = ancestry(records), set(used)
    present = {r.key for r in records if r.kind in PHYSICAL}
    direct, readout, old, withheld = [], [], [], []
    for r in records:
        roots = tree[r.key]
        real = {x for x in roots if physical(x)}
        if r.kind in PHYSICAL:
            (old if r.key in used else direct).append(r.key)
            used.add(r.key)
        elif any(x.startswith("unknown:") for x in roots):
            withheld.append(r.key)
        elif proxy and real and not real & (used | present):
            direct.append(r.key)
            used |= real
        else:
            readout.append(r.key)
    return Decision(tuple(direct), tuple(readout), tuple(old), tuple(withheld)), used


def budgets(tokens):
    """{token: {root: share}}: a key with several parents is split evenly between them (handbook 6.5)."""
    return {k: {r: 1 / len(roots) for r in roots} for k, roots in tokens.items()}
