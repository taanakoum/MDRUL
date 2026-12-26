"""One training stage: optimizer, schedule, epoch choice, exact restoration, and a record of what happened (handbook 10.1)."""
import copy
import math
import time

import torch

DECAY, CLIP, WARM, LAST = 0.01, 1.0, 0.05, 0.01
UNDECAYED = ("norm", "rate", "raw", "alpha", "beta", "offset", "spread", "log_sd", "query", "pool", "embedding", "level", "empty", "unknown", "hidden", "age")


def round_up(x):
    return int(math.floor(x + 0.5))


def decays(name, p):
    return p.ndim >= 2 and not any(k in name.lower() for k in UNDECAYED)


def optimizer(named, steps):
    """named: [(name, parameter, learning rate)]. Weight decay on weight matrices only; 5% warm-up, cosine to 1%."""
    seen, groups = set(), {}
    for name, p, rate in named:
        if id(p) in seen:
            raise ValueError(f"{name} would be updated twice")
        seen.add(id(p))
        groups.setdefault((rate, DECAY if decays(name, p) else 0.0), []).append(p)
    opt = torch.optim.AdamW([dict(params=ps, lr=lr, weight_decay=d) for (lr, d), ps in groups.items()], betas=(0.9, 0.999), eps=1e-8)
    warm = max(1, math.ceil(WARM * steps))

    def factor(i):
        return (i + 1) / warm if i < warm else LAST + (1 - LAST) * 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, steps - warm)))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


class freeze:
    """Trains only the parameters named by `allowed` and keeps every other module in evaluation mode, so a frozen part gives
    the same numbers every time. Restores the previous flags afterwards."""

    def __init__(self, root, allowed):
        """allowed: {parameter name: learning rate} of `root`."""
        self.root, self.allowed = root, allowed

    def __enter__(self):
        unknown = set(self.allowed) - {n for n, _ in self.root.named_parameters()}
        if unknown:
            raise KeyError(f"no such parameters: {sorted(unknown)[:5]}")
        self.flags = {n: p.requires_grad for n, p in self.root.named_parameters()}
        for n, p in self.root.named_parameters():
            p.requires_grad_(n in self.allowed and self.flags[n])
        self.train(True)
        return self

    def train(self, on):
        """Dropout runs only in modules that are themselves being trained."""
        self.root.eval()
        if on:
            for name, m in self.root.named_modules():
                own = [p for p in m.parameters()]
                if own and all(p.requires_grad for p in own):
                    m.train()

    def named(self):
        return [(n, p, self.allowed[n]) for n, p in self.root.named_parameters() if p.requires_grad]

    def __exit__(self, *_):
        for n, p in self.root.named_parameters():
            p.requires_grad_(self.flags[n])
        self.root.eval()


def norms(named):
    """Gradient norm per top-level module, before clipping."""
    out = {}
    for n, p, _ in named:
        if p.grad is not None:
            k = n.split(".")[0]
            out[k] = out.get(k, 0.0) + float(p.grad.double().square().sum())
    return {k: math.sqrt(v) for k, v in out.items()}


def run(name, root, allowed, step, per_epoch, ceiling, monitor=None, patience=10, epochs=None, extra=(), start=False, accept=None, after=None, log=print):
    """Trains one stage and leaves `root` at its best epoch, buffers included.

    step(update, planned) returns (loss, record); monitor() returns a number to minimize, or (number, record).
    epochs: train exactly this long without a monitor (refits). start: the untrained state competes too, so a stage that
    helps nowhere is undone. accept(record) may refuse an epoch. extra: [(name, module)] of temporary parts trained along."""
    begun, planned = time.monotonic(), max(1, per_epoch * (ceiling if epochs is None else epochs))
    parts = [root, *(m for _, m in extra)]
    snap = lambda: [copy.deepcopy(m.state_dict()) for m in parts]  # noqa: E731
    history, best = [], None
    with freeze(root, allowed) as gate:
        named = gate.named() + [(f"{k}.{n}", p, m.rate) for k, m in extra for n, p in m.named_parameters() if p.requires_grad]
        if not named:
            raise ValueError(f"{name} has nothing to train")
        opt, schedule = optimizer(named, planned)

        def judge(epoch, row):
            nonlocal best
            for m in parts:
                m.eval()
            with torch.no_grad():
                got = monitor()
            score, record = got if isinstance(got, tuple) else (got, {})
            ok = math.isfinite(score) and (accept is None or accept(record))
            history.append(dict(row, epoch=epoch, monitor=score, accepted=ok, **{f"monitor_{k}": v for k, v in record.items()}))
            if ok and (best is None or score < best[0]):
                best = (score, epoch, snap())
        if start and monitor is not None and epochs is None:
            judge(0, {})
        update = 0
        for epoch in range(1, (ceiling if epochs is None else epochs) + 1):
            rows, sizes = [], []
            for _ in range(per_epoch):
                gate.train(True)
                for _, m in extra:
                    m.train()
                opt.zero_grad(set_to_none=True)
                loss, record = step(update, planned)
                if loss is None:
                    continue
                if not torch.isfinite(loss):
                    raise ArithmeticError(f"{name}: loss is not finite at update {update}: {record}")
                loss.backward()
                sizes.append(norms(named))
                torch.nn.utils.clip_grad_norm_([p for _, p, _ in named], CLIP, error_if_nonfinite=True)
                opt.step(), schedule.step()
                if after is not None:
                    after()
                update += 1
                rows.append(dict(record, loss=float(loss.detach())))
            row = dict(updates=update, **average(rows), **{f"grad_{k}": v for k, v in average(sizes).items()})
            if monitor is None or epochs is not None:
                history.append(dict(row, epoch=epoch))
                continue
            judge(epoch, row)
            if epoch - (0 if best is None else best[1]) >= patience:
                break
    if best is not None:
        for m, state in zip(parts, best[2]):
            m.load_state_dict(state)
    elif epochs is None and monitor is not None:
        raise ArithmeticError(f"{name}: no epoch passed its acceptance rule")
    out = dict(stage=name, best_epoch=best[1] if best else epochs, monitor=best[0] if best else None, epochs_run=history[-1]["epoch"] if history else 0,
               updates=update, trained=sum(p.numel() for _, p, _ in named), seconds=round(time.monotonic() - begun, 1), history=history)
    log(f"{name}: best epoch {out['best_epoch']} of {out['epochs_run']}, monitor {out['monitor']}, {out['seconds']} s")
    return out


def average(rows):
    """Mean of each entry over the updates in which it was supported, plus how many those were."""
    keys = dict.fromkeys(k for r in rows for k in r)
    out = {}
    for k in keys:
        v = [r[k] for r in rows if r.get(k) is not None]
        out[k] = sum(v) / len(v) if v else None
        if len(v) != len(rows):
            out[f"n_{k}"] = len(v)
    return out
