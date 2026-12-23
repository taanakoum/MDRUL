"""Early-stopping score on the monitor tool: WP05's 16-view criterion, or a log score where the outcome is not exact."""
import numpy as np
import torch
from wp05.fusion import distribution
from wp05.pilot import criterion, suites
from wp06.model import objective

from objectives.survival import EXACT, mixture_loss, sequence_loss


class Monitor:
    def __init__(self, fit, tools):
        self.fit, self.tools, self.cases = fit, tools, {}

    def views(self, u):
        if u not in self.cases:
            rows = []
            for name, v in suites(False):
                trace = self.fit.replay(u, v, train=True)
                b = self.fit.batch([u], [trace], keep=True)
                o = self.fit.outcome([u], [trace], b)
                rows.append((name, self.fit.key(trace), trace, o, b["query"] & (o["kind"] > 0)))
            self.cases[u] = rows
        return self.cases[u]

    def exact(self, u):
        return self.fit.labels.tails[u][0] == EXACT

    @torch.no_grad()
    def score(self, stage):
        out = []
        for u in self.tools:
            seen, metrics = {}, {}
            for name, key, trace, outcome, keep in self.views(u):
                if key not in seen:
                    if not keep.any() and stage != "hmm":
                        raise ValueError(f"monitor tool {u} has no usable outcome in view {name}")
                    seen[key] = self.one(stage, u, trace, outcome, keep)
                metrics[name] = seen[key]
            out.append(criterion(metrics))
        return float(np.mean(out))

    def one(self, stage, u, trace, outcome, keep):
        fit = self.fit
        b = fit.batch([u], [trace], keep=True)
        if stage == "fusion":
            mu, sd, mean = distribution(fit.evidence(b, b["c_event"])["direct"])
            if self.exact(u):
                return float((mean[keep] - outcome["exact"][keep]).abs().mean())
            value = mixture_loss(mu.new_zeros((*mu.shape, 1)), mu[..., None], sd[..., None], outcome["kind"],
                                 outcome["exact"], outcome["lower"], outcome["upper"])
            return float(value[keep].mean())
        o = fit.model(b)
        if stage == "hmm":
            if self.exact(u):
                return float(objective(o, outcome["exact"], b["query"], fit.gap([u], [trace]), "hmm")[1])
            return float(sequence_loss(o["filtered"], o["q"], o["regularizer"], fit.tail([u], [trace]))[1])
        if self.exact(u):
            return float((o["mean"][keep] - outcome["exact"][keep]).abs().mean())
        value = mixture_loss(o["filtered"].log_gamma, o["mu"], o["sd"], outcome["kind"], outcome["exact"], outcome["lower"],
                             outcome["upper"])
        return float(value[keep].mean())
