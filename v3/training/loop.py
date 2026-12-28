"""One training stage that can stop at any moment and go on exactly where it was (V3 handbook 10, "Executable stage contract").

Optimizer, schedule, clipping, epoch choice and records are those of `v21.training.loop`; a test holds the two to the same numbers. New:
a side file with everything the next epoch depends on (parameters, buffers, optimizer, schedule, random state, best epoch so far, history
and what the stage carries along), written at the end of an epoch and dropped when the stage is finished."""
import copy
import math
import os
import time

import torch

from v3 import device
from v21.training.loop import CLIP, average, freeze, norms, optimizer


class Halt(RuntimeError):
    """The job is about to end: the running stage has been written down and goes on in the next job."""


class Saver:
    """The side file of one running stage. every_s: at most one write in this many seconds; at once when `halt` is set, for example by the
    signal that a cluster sends before it ends a job."""
    halt = False

    def __init__(self, path, every_s=300.0):
        self.path, self.every_s, self.last = path, every_s, time.monotonic()

    def load(self):
        return torch.load(self.path, weights_only=False) if self.path.exists() else None  # written by this program only

    def due(self):
        return Saver.halt or time.monotonic() - self.last >= self.every_s

    def save(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        side = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
        torch.save(device.on_cpu(data), side)
        for _ in range(100):
            try:
                os.replace(side, self.path)
                break
            except PermissionError:  # a virus scanner may hold the old file for a moment
                time.sleep(0.1)
        else:
            raise PermissionError(self.path)
        self.last = time.monotonic()

    def clear(self):
        self.path.unlink(missing_ok=True)


def run(name, root, allowed, step, per_epoch, ceiling, monitor=None, patience=10, epochs=None, extra=(), start=False, accept=None, after=None, log=print,
        saver=None, carry=None):
    """As `v21.training.loop.run`. saver: a Saver or None. carry: (get, put) of what the stage keeps outside its modules, for example
    stored passes, a teacher average or loss weights; get() must return something torch can write."""
    begun, planned = time.monotonic(), max(1, per_epoch * (ceiling if epochs is None else epochs))
    parts, last = [root, *(m for _, m in extra)], ceiling if epochs is None else epochs
    snap = lambda: [copy.deepcopy(m.state_dict()) for m in parts]  # noqa: E731
    history, best, update, first, spent = [], None, 0, 1, 0.0
    device.peak_mb(start=True)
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
        old = None if saver is None else saver.load()
        if old is not None:
            if old["names"] != [n for n, _, _ in named] or old["planned"] != planned:
                raise ValueError(f"{name}: the side file belongs to another run")
            for m, state in zip(parts, old["parts"]):
                m.load_state_dict(state)
            opt.load_state_dict(old["optimizer"]), schedule.load_state_dict(old["schedule"])
            history, best, update, first, spent = old["history"], device.here(old["best"]), old["update"], old["epoch"] + 1, old["seconds"]
            if carry is not None:
                carry[1](device.here(old["carry"]))
            device.set_random_state(old["random"])
            log(f"{name}: goes on after epoch {old['epoch']}")
            if old["finished"]:
                first = last + 1
        elif start and monitor is not None and epochs is None:
            judge(0, {})
        for epoch in range(first, last + 1):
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
            row = dict(updates=update, seconds=round(spent + time.monotonic() - begun, 2), **average(rows), **{f"grad_{k}": v for k, v in average(sizes).items()})
            done = False
            if monitor is None or epochs is not None:
                history.append(dict(row, epoch=epoch))
            else:
                judge(epoch, row)
                done = epoch - (0 if best is None else best[1]) >= patience
            if saver is not None and saver.due():
                saver.save(dict(names=[n for n, _, _ in named], planned=planned, parts=snap(), optimizer=opt.state_dict(), schedule=schedule.state_dict(), history=history,
                                best=best, update=update, epoch=epoch, seconds=spent + time.monotonic() - begun, random=device.random_state(),
                                carry=None if carry is None else carry[0](), finished=done))
                if Saver.halt:
                    raise Halt(f"{name}: stopped after epoch {epoch}")
            if done:
                break
    if best is not None:
        for m, state in zip(parts, best[2]):
            m.load_state_dict(state)
    elif epochs is None and monitor is not None:
        raise ArithmeticError(f"{name}: no epoch passed its acceptance rule")
    out = dict(stage=name, best_epoch=best[1] if best else epochs, monitor=best[0] if best else None, epochs_run=history[-1]["epoch"] if history else 0,
               updates=update, peak_mb=device.peak_mb(), trained=sum(p.numel() for _, p, _ in named), seconds=round(spent + time.monotonic() - begun, 1), history=history)
    log(f"{name}: best epoch {out['best_epoch']} of {out['epochs_run']}, monitor {out['monitor']}, {out['seconds']} s")
    return out
