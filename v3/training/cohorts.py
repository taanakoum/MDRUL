"""Which tools, folds and endpoint a run is about (V3 handbook 2.2, 2.3, 13). The dataset is part of an arm: its role options name it. So runs on two
datasets never share a name, a stage or a table, and scores of two endpoints are never averaged or put side by side.

Nonastreda: `released`, the time at which a power law fitted to measured wear reaches 110 um. The tools' wear limit is not declared by the source.
MATWI: `released`, the end of the recording, a proxy and no failure; `wear200`, the first reading of at least 200 um, known as an interval between two
readings or as not reached. The second is a limit that the source declares, so the structural branch may answer there."""
import ast
import hashlib
from functools import lru_cache
from pathlib import Path

MAIN = "nonastreda"
HOLDOUTS = ("to_matwi", "to_nonastreda", "to_qit", "to_matwi_of3", "to_nonastreda_of3")    # one dataset is held out as a whole (13.1, `v3.training.domains`): a single fold
FOLDS = dict(nonastreda=range(10), matwi=range(5), **dict.fromkeys(HOLDOUTS, range(1)))
ROTATIONS = dict(nonastreda=dict(inner=4, finalist=9, locked=9), matwi=dict(inner=4, finalist=4, locked=4),   # MATWI has four released inner folds
                 **dict.fromkeys(HOLDOUTS, dict(inner=4, finalist=4, locked=4)))
VERSIONS = dict(nonastreda=("released",), matwi=("released", "wear200"), **dict.fromkeys(HOLDOUTS, ("wear110",)))


def of(arm):
    """(dataset, version of the endpoint) of an arm."""
    from v3.training import arms

    options = arms.configure(arm)[2]
    got = options.get("dataset", MAIN), options.get("version", "released")
    if got[0] not in VERSIONS or got[1] not in VERSIONS[got[0]]:
        raise ValueError(f"{arm}: no endpoint {got}")
    return got


def shared(names):
    """The one cohort of these arms. Two endpoints have no common scale."""
    got = {of(n) for n in names}
    if len(got) != 1:
        raise ValueError(f"these arms are about different endpoints and cannot be compared: {sorted(got)}")
    return got.pop()


@lru_cache(maxsize=1)
def matwi_code():
    """MATWI's own data code; the hash of the training code does not cover it."""
    here = Path(__file__).resolve().parents[2] / "v21/matwi"
    return hashlib.sha256("".join(ast.dump(ast.parse((here / n).read_text(encoding="utf8"))) for n in ("features.py", "source.py", "roles.py")).encode()).hexdigest()[:12]


def material(fold, role, rotations, seed, dataset=MAIN, **options):
    """(role, monitor, validation) with outcomes of the fit and monitor tools only."""
    if dataset == MAIN:
        from v21.training import roles
        return roles.refit(fold, seed=seed, **options) if role == "refit" else roles.inner(fold, int(role[5:]), rotations, seed=seed, **options)
    if dataset in HOLDOUTS:
        from v3.training import domains
        if fold != 0:
            raise ValueError("a held-out dataset has one fold: all of its tools")
        return domains.material(dataset, role, seed=seed, **options)
    if dataset != "matwi":
        raise ValueError(dataset)
    from v21.matwi import roles
    if rotations != roles.ROTATIONS:
        raise ValueError(f"MATWI has {roles.ROTATIONS} released rotations, not {rotations}")
    got = roles.refit(fold, seed=seed, **options) if role == "refit" else roles.inner(fold, int(role[5:]), seed=seed, **options)
    source = got[0].source
    source.name += f"/{matwi_code()}"
    source.dataset = "matwi"
    limit = roles.LIMIT_UM if options.get("version") == "wear200" else None
    source.wear_limit_um = limit                             # a limit declared by the source: simulated wear may answer when it is crossed
    source.reading_limit_um = limit                          # what a reading says about the endpoint; nothing, where that is the end of a recording
    return got


def rotations(dataset, fold, count):
    if dataset == MAIN:
        from v21.training import roles
        return roles.rotations(fold, count)
    if dataset in HOLDOUTS:
        from v3.training import domains
        return domains.rotations(dataset, count)
    from v21.matwi import roles
    return roles.rotations(fold)


def outcomes(dataset, version, tools=None):
    """Labels of these tools, or of all. The caller records the look (`v3.evaluation.compare.exposed`)."""
    if dataset in HOLDOUTS:
        from v3.training import domains
        return domains.outcomes(dataset, tools)
    if dataset == MAIN:
        from v21.training import roles
    else:
        from v21.matwi import roles
    return roles.outcomes(sorted(tools or {u for f in FOLDS[dataset] for u in roles.test_tools(f)}), version)
