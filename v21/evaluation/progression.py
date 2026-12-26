"""Simple models of how measured wear grows, as controls for the shared-speed progression (handbook 7.10, 16.6.3; V21-N3).

They forecast later readings of a tool from its earlier readings, so they belong to the setting with measured support; the
network never sees a reading of the tool. Fitted on fit tools only. Wear in 30 um, time in 1000 cutting seconds.

  reading = curve(time) + position offset + deviation of the tool + noise

  fixed        the tool deviates by a constant (fixed offsets, random level)
  slope        by a constant and a slope
  independent  each position of the tool by its own constant and slope
  filter       by a level whose rate wanders: the same forecasts as a Kalman filter with level and rate
  shared       by a constant, and one speed stretches the time axis of all positions
Position offsets belong to the population and sum to zero."""
import data.source  # noqa: F401
import numpy as np
import torch

KINDS = ("fixed", "slope", "independent", "filter", "shared")
WEAR, TIME = 30.0, 1000.0
NODES = 9


def rows(wear, series, where):
    """{tool: (time s, position 1..4, um)} from measured wear {pass event: um}, in order of time."""
    out = {}
    names = {k.split("/")[0]: v for k, v in wear.items()}
    for u, s in series.items():
        got = [(t, where(str(e))[1], names[str(e).split("/")[0]]) for e, t in zip(s.ids, s.tau) if str(e).split("/")[0] in names]
        if got:
            t, b, w = map(np.array, zip(*got))
            out[u] = t.astype(float), b.astype(int), w.astype(float)
    return out


def permuted(table, rng):
    """Position labels exchanged among the readings of each tool; every position keeps its count."""
    return {u: (t, rng.permutation(b), w) for u, (t, b, w) in table.items()}


class Model:
    def __init__(self, kind):
        if kind not in KINDS:
            raise ValueError(kind)
        x, p = np.polynomial.hermite_e.hermegauss(NODES if kind == "shared" else 1)
        self.kind, self.nodes, self.log_p = kind, torch.from_numpy(x), torch.from_numpy(np.log(p / p.sum()))
        # curve (3), offsets (4, centred), then logs of: noise, level, slope, wandering rate, speed
        self.theta0 = torch.tensor([1.0, 0.5, 0.0, 0, 0, 0, 0, -1.6, -1.2, -1.2, -1.6, -1.6], dtype=torch.float64)
        self.theta = self.theta0.clone()

    @staticmethod
    def arrays(r):
        t, b, w = r
        return torch.from_numpy(np.asarray(t) / TIME), torch.from_numpy(np.asarray(b) - 1), torch.from_numpy(np.asarray(w) / WEAR)

    def mean(self, theta, t, b):
        """[nodes, N]"""
        s = t * torch.exp(self.nodes * theta[11].exp())[:, None] if self.kind == "shared" else t[None]
        offset = theta[3:7] - theta[3:7].mean()
        return theta[0] + theta[1] * s + theta[2] * s**2 + offset[b]

    def cov(self, theta, t, b, s, c):
        """Between readings at (t, b) and (s, c), without noise."""
        level, slope, wander = (2 * theta[8:11]).exp()
        x, y = t[:, None], s[None]
        out = level.expand(len(t), len(s))
        if self.kind in ("slope", "independent", "filter"):
            out = out + slope * x * y
        if self.kind == "independent":
            out = out * (b[:, None] == c[None])
        if self.kind == "filter":  # integrated random walk of the rate
            low = torch.minimum(x, y)
            out = out + wander * (low**3 / 3 + low**2 * (x - y).abs() / 2)
        return out

    def parts(self, theta, r):
        t, b, w = r
        k = self.cov(theta, t, b, t, b) + torch.eye(len(t), dtype=torch.float64) * (2 * theta[7]).exp()
        chol = torch.linalg.cholesky(k)
        z = torch.linalg.solve_triangular(chol, (w - self.mean(theta, t, b)).T, upper=False)  # [N, nodes]
        return chol, z, -0.5 * z.square().sum(0) - chol.diagonal().log().sum() - 0.5 * len(t) * np.log(2 * np.pi) + self.log_p

    def loss(self, theta, table):
        fit = sum(-torch.logsumexp(self.parts(theta, r)[2], 0) for r in table)
        return fit + 0.5 * ((theta - self.theta0)[7:] / 1.5).square().sum() + 0.5 * theta[3:7].square().sum()

    def fit(self, table):
        """table: {tool: (t, b, w)} of the fit tools."""
        data, theta = [self.arrays(r) for r in table.values()], self.theta0.clone().requires_grad_(True)
        go = torch.optim.LBFGS([theta], lr=1, max_iter=200, tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn="strong_wolfe")

        def closure():
            go.zero_grad()
            v = self.loss(theta, data)
            v.backward()
            return v
        go.step(closure)
        if not torch.isfinite(theta).all():
            raise ArithmeticError(f"{self.kind}: the fit diverged")
        self.theta = theta.detach()
        return self

    @torch.no_grad()
    def predict(self, seen, t, b):
        """Mean and sd in um of readings at (t, b) given the readings `seen` of the same tool (possibly none)."""
        t, b = torch.from_numpy(np.asarray(t, float) / TIME), torch.from_numpy(np.asarray(b) - 1)
        prior, k = self.mean(self.theta, t, b), self.cov(self.theta, t, b, t, b).diagonal()
        if len(seen[0]):
            r = self.arrays(seen)
            chol, z, log_w = self.parts(self.theta, r)
            a = torch.linalg.solve_triangular(chol, self.cov(self.theta, r[0], r[1], t, b), upper=False)  # [N, M]
            each, var = prior + (a.T @ z).T, k - a.square().sum(0)
        else:
            each, var, log_w = prior, k, self.log_p
        w = torch.softmax(log_w, 0)[:, None]
        m = (w * each).sum(0)
        return (m * WEAR).numpy(), ((var.clamp_min(0) + (w * (each - m) ** 2).sum(0) + (2 * self.theta[7]).exp()).sqrt() * WEAR).numpy()


def last_reading(seen, b, overall):
    """The newest reading at each position; at a position without one, the newest reading of all, else `overall`."""
    t, p, w = seen
    out = []
    for x in b:
        at = np.flatnonzero(p == x)
        out.append(w[at[-1]] if len(at) else w[-1] if len(w) else overall)
    return np.array(out, float)


def power_law(t, w):
    """(w0, a, p) of w0 + a (t / 1000 s)^p by least squares with p between 0.2 and 5 and a >= 0; None with fewer than 4 points."""
    t, w = np.asarray(t, float) / TIME, np.asarray(w, float)
    if len(t) < 4:
        return None
    best = None
    for p in np.arange(0.2, 5.01, 0.05):
        x = np.stack([np.ones_like(t), t**p], 1)
        c, *_ = np.linalg.lstsq(x, w, rcond=None)
        if c[1] < 0:
            c = np.array([w.mean(), 0.0])
        e = float(((x @ c - w) ** 2).sum())
        if best is None or e < best[0] - 1e-12:
            best = e, float(c[0]), float(c[1]), float(p)
    return best[1:]


def crossing(law, limit=110.0):
    """Cutting time in seconds at which the law reaches the limit; infinite if it never does."""
    w0, a, p = law
    if w0 >= limit:
        return 0.0
    return TIME * ((limit - w0) / a) ** (1 / p) if a > 0 else np.inf


def compare(fit, tool, shares=(0.25, 0.5, 0.75), seed=0, hidden=True):
    """Errors in um on later readings of `tool` = (t, b, w), for each control, prefix and distance in passes.

    fit: {tool: readings} of the fit tools. Returns rows dict(model, share, ahead, error, sd, position_hidden). With hidden, each
    position in turn is withheld from the prefix and forecast from the other three: a shared deviation should carry over, an
    independent one cannot."""
    models = {k: Model(k).fit(fit) for k in KINDS}
    rng = np.random.default_rng([seed, 73])
    mixed_fit, mixed = permuted(fit, rng), permuted(dict(x=tool), rng)["x"]
    models_mixed = {k: Model(k).fit(mixed_fit) for k in ("fixed", "slope", "shared")}
    t, b, w = tool
    first = float(np.mean([r[2][0] for r in fit.values()]))
    out = []
    for share in shares:
        n = max(1, round(share * len(t)))
        ahead = np.arange(n, len(t)) - n + 1
        if not len(ahead):
            continue
        seen, truth = (t[:n], b[:n], w[:n]), w[n:]

        def add(name, m, sd=None, on=slice(None), away=False, truth=truth, ahead=ahead, share=share):
            sd = np.full(len(m), np.nan) if sd is None else sd
            out.extend(dict(model=name, share=share, ahead=int(a), error=float(e), sd=float(s), position_hidden=away) for a, e, s in zip(ahead[on], m - truth[on], sd))
        add("last reading", last_reading(seen, b[n:], first))
        for k, m in models.items():
            add(k, *m.predict(seen, t[n:], b[n:]))
        for k, m in models_mixed.items():
            add(f"{k}, positions shuffled", *m.predict((t[:n], mixed[1][:n], w[:n]), t[n:], mixed[1][n:]))
        for x in range(1, 5) if hidden else ():
            keep, on = b[:n] != x, b[n:] == x
            if keep.sum() >= 3 and on.any():
                rest = tuple(v[:n][keep] for v in tool)
                for k, m in models.items():
                    add(k, *m.predict(rest, t[n:][on], b[n:][on]), on=on, away=True)
                add("last reading", last_reading(rest, b[n:][on], first), on=on, away=True)
    return out
