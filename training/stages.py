"""What each stage trains and the loss it uses. Exact-only batches use WP05's and WP06's own loss functions."""
import torch
from wp05.fusion import distribution, losses
from wp06.model import objective

from models.decomposition import redundancy
from models.state_mapping import class_loss
from models.wear import wear_loss
from objectives import robustness, trajectory
from objectives.survival import EXACT, NONE, mixture_loss, per_tool, prediction_loss, sequence_loss


def modules(fit, stage):
    """[(module, learning rate)] of a stage; everything else is frozen. The first entries follow WP09's order."""
    r = fit.rates
    if stage == "fusion":
        return [(fit.evidence, r["fusion"]), (fit.conditions, r["condition"])]
    m = fit.model
    fit.evidence.requires_grad_(stage == "tune")
    out = [(m.hmm, r["hmm"] if stage == "hmm" else 1e-4 if stage == "tune" else fit.arm.joint_hmm_rate),
           (m.experts.trunk, r["trunk"]), (m.experts.heads, r["heads"])]
    if m.experts.widen is not None:
        out.append((m.experts.widen, r["trunk"]))
    if m.arch.readout == "compact":
        out.append((m.experts.compact, r["trunk"]))
    if m.labels is not None:
        out.append((m.labels, r["heads"]))
    m.hmm.requires_grad_(stage != "expert")
    for x, _ in out[1:]:
        x.requires_grad_(stage != "hmm")
    if stage == "tune":
        e, wear = fit.evidence, set() if fit.evidence.wear_head is None else set(fit.evidence.wear_head.parameters())
        adapters = set(e.adapters.parameters())
        out += [(_Group(e, lambda p: p in adapters), 3e-5),
                (_Group(e, lambda p: p not in adapters and p not in wear), 1e-4)]
    if fit.evidence.wear_head is not None:
        fit.evidence.wear_head.requires_grad_(stage != "hmm")
        out.append((fit.evidence.wear_head, r["heads"]))
    return out


class _Group:
    """Part of a module's parameters, in the form the optimizer expects."""

    def __init__(self, module, keep):
        self.rows = [(n, p) for n, p in module.named_parameters() if keep(p)]

    def named_parameters(self):
        return iter(self.rows)

    def parameters(self):
        return (p for _, p in self.rows)


def direct_loss(out, outcome, query):
    """WP05's loss for the direct head and the three single-modality heads, for any outcome kind."""
    if ((outcome["kind"] == EXACT) | (outcome["kind"] == NONE)).all():
        return losses(out, outcome["exact"].float(), query)

    def one(raw, keep):
        mu, sd, mean = distribution(raw)
        zero = mu.new_zeros((*mu.shape, 1), dtype=torch.float64)
        return prediction_loss(zero, mu[..., None], sd[..., None], mean, outcome, keep)
    total = one(out["direct"], query)
    aux = [mixture_loss(m.new_zeros((*m.shape, 1)), m[..., None], s[..., None], torch.where(k, outcome["kind"], NONE),
                        outcome["exact"], outcome["lower"], outcome["upper"])
           for i in range(3) for m, s, _ in [distribution(out["aux"][:, :, i])]
           for k in [query & out["seen"][:, :, i]]]
    keep = [query & out["seen"][:, :, i] & (outcome["kind"] != NONE) for i in range(3)]
    rows = lambda v: torch.stack(v, 1).flatten(0, 1)  # noqa: E731  (one row per tool and modality, as in WP05)
    return total + 0.2 * per_tool(rows(aux), rows(keep))


def fusion(fit, x):
    """Stage S4: direct remaining life, wear, and the optional terms of the arm."""
    b, w = x.batch, fit.arm.w
    out = fit.evidence(b, b["c_event"])
    total = direct_loss(out, x.outcome, b["query"])
    if w("wear"):
        head = fit.evidence.wear_head
        total = total + w("wear") * wear_loss(head(*fit.evidence.wear_inputs(out)), x.wear, head.scale)
    if w("redundancy"):
        total = total + w("redundancy") * redundancy(out["shared"], out["private"], out["fresh"])
    if x.clean is not None and (w("rank") or w("confidence")):
        clean = fit.evidence(x.clean, x.clean["c_event"])
        pairs = robustness.pairs(clean, x.damaged) & out["fresh"]
        name = "trust" if fit.evidence.trust is not None else "reliability"
        total = total + w("rank") * robustness.quality_order(clean[name], out[name], pairs)
        sd = [distribution(o["direct"])[1] for o in (clean, out)]
        total = total + w("confidence") * robustness.no_false_confidence(*sd, pairs.any(-1) & b["query"])
    return total


def extras(fit, x, out):
    """Terms added to the expert loss of stages S6 and S7."""
    b, w, total = x.batch, fit.arm.w, 0.0
    if w("wear"):
        total = total + w("wear") * wear_loss(out["wear"], x.wear, fit.evidence.wear_head.scale)
    if w("classes"):
        total = total + w("classes") * class_loss(out["used"], x.classes)
    if w("clock"):
        total = total + w("clock") * trajectory.clock(out["mean"], b["times"], b["query"])
    if w("rising"):
        total = total + w("rising") * trajectory.rising(out["mean"], b["times"], b["query"])
    if w("optimism"):
        total = total + w("optimism") * trajectory.optimism(out["mean"], x.outcome, b["query"])
    if w("risk"):
        total = total + w("risk") * trajectory.risk(out["gamma"], out["mu"], out["sd"], x.outcome, b["query"])
    return total


def state(fit, x, stage):
    """Stages S5 (hmm), S6 (expert), S7a (joint) and S7b (tune)."""
    b, model = x.batch, fit.model
    e = model.encode(b, grad=stage == "tune")
    out = model.predict(e)
    if stage == "tune":  # the density term sees a detached observation, so it cannot shrink the encoder's output
        still = model.predict(e, detached=True)
        return (sequence_loss(still["filtered"], still["q"], still["regularizer"], x.tail)[0]
                + _expert(out, x) + extras(fit, x, out))
    if x.exact:
        total = objective(out, x.outcome["exact"], b["query"], x.tail["gap"], stage)[0]
    else:
        total = 0.0
        if stage != "expert":
            total = total + sequence_loss(out["filtered"], out["q"], out["regularizer"], x.tail)[0]
        if stage != "hmm":
            total = total + _expert(out, x)
    return total if stage == "hmm" else total + extras(fit, x, out)


def _expert(out, x):
    return prediction_loss(out["filtered"].log_gamma, out["mu"], out["sd"], out["mean"], x.outcome, x.batch["query"])
