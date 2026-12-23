"""The ten report figures of guide 16.2. Each states dataset, endpoint, query, support and number of tools.

Every tool is drawn, never a chosen one. Colours belong to things, not ranks: slot 1 is the arm, grey its reference.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from evaluation import calibration, decisions, robustness, stability  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, GREY, INK, SOFT = "#257de0", "#f47230", "#00b894", "#f2a600", "#a8a8a8", "#191919", "#666666"
SOURCE = {"F": ("Force", BLUE), "I": ("Tool photo", ORANGE), "T": ("Text", AQUA)}
STAGES = ("#84b9f3", "#519ced", "#2370cd", "#0f4a96")  # ordered stages: one hue, light to dark
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c8c8c8",
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.grid": True,
                     "grid.color": "#ececec", "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.8,
                     "legend.frameon": False, "figure.dpi": 130, "axes.titlesize": 9, "axes.titlelocation": "left"})


def finish(fig, path, title, tools, support="none"):
    """Title, the facts every figure must state, and the file."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.text(0.01, 0.005, f"Nonastreda | endpoint: 110 µm flank wear (cutting time) | forecast at pass end | support from the tool: "
             f"{support} | {tools} tools | exploratory", fontsize=7, color=SOFT)
    fig.tight_layout(rect=(0, 0.025, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def grid(n, height=1.9, columns=5, **k):
    rows = -(-n // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(11, height * rows + 0.8), squeeze=False, **k)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def timeline(traces, path):
    """traces: {tool: packets}. When each source was recorded, and which forecasts could use it."""
    fig, axes = plt.subplots(len(traces), 1, figsize=(11, 0.75 * len(traces) + 1.2), squeeze=False, sharex=True)
    for ax, (u, trace) in zip(axes.flat, sorted(traces.items())):
        for y, (k, (name, colour)) in enumerate(SOURCE.items()):
            seen = [(p.readings[k].capture, p.time) for p in trace if k in p.readings]
            if seen:
                a, b = np.array(seen).T
                ax.scatter(b, np.full(len(b), y), s=9, color=colour, label=name)
                late = b > a
                ax.hlines(np.full(late.sum(), y), a[late], b[late], color=colour, lw=1)
        t = [p.time for p in trace if p.query]
        ax.scatter(t, np.full(len(t), 3), marker="|", s=30, color=INK, lw=0.8, label="Forecast")
        ax.set(yticks=[], ylim=(-0.6, 3.6), ylabel=u)
        ax.grid(False)
    axes.flat[-1].set_xlabel("Cutting time of delivery (s); a line leads back to the time of recording")
    axes.flat[0].legend(ncol=4, loc="lower right", bbox_to_anchor=(1, 1.0))
    return finish(fig, path, "When evidence arrives", len(traces))


def activation(shares, path):
    """shares: {tool: {number of independent sources at a forecast: share}}."""
    tools = sorted(shares)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    left = np.zeros(len(tools))
    for n, colour in zip(range(4), ("#e4e4e4", "#84b9f3", "#2370cd", "#0e3d7e")):
        v = np.array([shares[u].get(n, 0.0) for u in tools])
        ax.barh(tools, v, left=left, height=0.62, color=colour, edgecolor="white", linewidth=1.5, label=f"{n} sources")
        left += v
    ax.set(xlim=(0, 1), xlabel="Share of forecasts")
    ax.invert_yaxis()
    ax.legend(ncol=4, loc="lower right", bbox_to_anchor=(1, 1.0))
    return finish(fig, path, "Physically independent new sources at each forecast", len(tools))


def paired(arm, reference, names, path):
    """arm, reference: {tool: MAE}. One line per tool."""
    tools = sorted(arm, key=lambda u: arm[u] - reference[u])
    y = np.arange(len(tools))
    a, b = (np.array([d[u] for u in tools]) for d in (arm, reference))
    fig, ax = plt.subplots(figsize=(8, 0.33 * len(tools) + 1.6))
    ax.hlines(y, a, b, color="#d8d8d8", lw=2)
    ax.scatter(b, y, s=42, color=GREY, label=names[1], zorder=3)
    ax.scatter(a, y, s=42, color=BLUE, label=names[0], zorder=4)
    for i, d in enumerate(a - b):
        ax.annotate(f"{d:+.0f}", (max(a[i], b[i]), i), xytext=(8, 0), textcoords="offset points", va="center", color=SOFT)
    ax.set(yticks=y, yticklabels=tools, xlabel="Mean absolute error (s)", xlim=(0, None))
    ax.margins(x=0.1)
    ax.legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1.0))
    return finish(fig, path, f"Error per tool: {names[0]} against {names[1]}", len(tools))


def wear(records, truth, path):
    """records: {tool: forecast}; truth: {tool: {event: um}}."""
    fig, axes = grid(len(records), sharex=True, sharey=True)
    for ax, (u, p) in zip(axes, sorted(records.items())):
        t = np.array(p["tau_s"])
        ax.axhline(110, color=SOFT, lw=0.8, ls=(0, (4, 3)))
        m = [i for i, e in enumerate(p["events"]) if truth[u].get(e) is not None]
        ax.scatter(t[m], [truth[u][p["events"][i]] for i in m], s=8, color=GREY, label="Measured")
        ax.plot(t, [w[0] for w in p["wear"]], color=BLUE, label="Predicted")
        ax.set_title(u)
    axes[0].legend(loc="lower right", fontsize=7)
    fig.supxlabel("Cutting time (s)", fontsize=9, color=SOFT, y=0.035)
    fig.supylabel("Flank wear (µm); dashed: 110", fontsize=9, color=SOFT)
    return finish(fig, path, "Wear on unseen tools", len(records))


def posterior(records, inspections, path):
    """State probabilities over time, with a tick where a photo was delivered. inspections: {tool: [seconds]}."""
    fig, axes = grid(len(records), sharey=True)
    for ax, (u, p) in zip(axes, sorted(records.items())):
        ax.stackplot(p["tau_s"], np.array(p["stage"]).T[:4], colors=STAGES, labels=[f"Stage {i}" for i in range(1, 5)],
                     edgecolor="white", linewidth=0.4)
        ax.scatter(inspections[u], np.full(len(inspections[u]), 1.05), marker="|", s=14, color=INK, lw=0.7, label="Photo")
        ax.set(title=u, ylim=(0, 1.1))
        ax.grid(False)
    handles = axes[0].get_legend_handles_labels()
    fig.legend(*handles, ncol=5, loc="upper right", fontsize=8)
    fig.supxlabel("Cutting time (s)", fontsize=9, color=SOFT, y=0.035)
    fig.supylabel("Probability", fontsize=9, color=SOFT)
    return finish(fig, path, "State probabilities (stages are not observed faults)", len(records))


def revisions(records, path):
    """Change between forecasts, split into state and expert parts."""
    fig, axes = grid(len(records), sharex=True, sharey=True)
    for ax, (u, p) in zip(axes, sorted(records.items())):
        r, t = stability.revision(p), p["tau_s"][1:]
        ax.axhline(0, color="#c8c8c8", lw=0.8)
        ax.plot(t, r["state"], color=BLUE, lw=1.3, label="State probabilities")
        ax.plot(t, r["expert"], color=ORANGE, lw=1.3, label="Experts")
        ax.set_title(u)
    axes[0].legend(loc="best", fontsize=7)
    fig.supxlabel("Cutting time (s)", fontsize=9, color=SOFT, y=0.035)
    fig.supylabel("Change of the forecast (s)", fontsize=9, color=SOFT)
    return finish(fig, path, "Where forecast changes come from", len(records))


def ribbons(records, truth, scales, path):
    """Raw and calibrated 90% intervals. scales: {tool: factor from inner forecasts of its fold}."""
    fig, axes = grid(len(records), sharex=True, sharey=True)
    for ax, (u, p) in zip(axes, sorted(records.items())):
        t, (lo, hi) = p["tau_s"], calibration.scaled(p, scales[u])
        ax.fill_between(t, lo, hi, color="#cce3fd", label="90%, calibrated", lw=0)
        ax.fill_between(t, p["lo"], p["hi"], color="#84b9f3", label="90%, raw", lw=0)
        ax.plot(t, p["mean"], color=BLUE, label="Forecast")
        keep = [i for i, e in enumerate(p["events"]) if truth[u].get(e)]
        ax.plot([t[i] for i in keep], [truth[u][p["events"][i]] for i in keep], color=INK, lw=1.2, label="True")
        ax.set_title(u)
    top = np.quantile(np.concatenate([p["hi"] for p in records.values()]), 0.9)
    axes[0].set_ylim(0, top)
    axes[0].legend(loc="upper right", fontsize=6)
    fig.supxlabel("Cutting time (s)", fontsize=9, color=SOFT, y=0.035)
    fig.supylabel(f"Remaining life (s), cut at {top:.0f}", fontsize=9, color=SOFT)
    return finish(fig, path, "Remaining life with intervals", len(records))


def outage_calibration(table, path, tools):
    """table: evaluation.robustness.table()."""
    names = sorted(table, key=lambda n: (n.split("/")[0], n != f"{n.split('/')[0]}/natural", n))
    v = [100 * table[n]["coverage90"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(names) + 1.5))
    ax.axvline(90, color=SOFT, lw=1, ls=(0, (4, 3)))
    ax.hlines(range(len(names)), 90, v, color="#d8d8d8", lw=2)
    ax.scatter(v, range(len(names)), s=42, color=BLUE, zorder=3)
    for i, (x, n) in enumerate(zip(v, names)):
        ax.annotate(f"{x:.0f}% · width {table[n]['width_s']:.0f} s", (max(x, 90), i), xytext=(8, 0), textcoords="offset points",
                    va="center", color=SOFT, fontsize=8)
    ax.set(yticks=range(len(names)), yticklabels=names, xlabel="Coverage of the raw 90% interval (%); dashed: target", xlim=(0, 135),
           xticks=range(0, 101, 20))
    ax.invert_yaxis()
    return finish(fig, path, "Coverage when sources are lost or late", tools)


def severity(curves, path, tools, held_out=("force/drift", "image/obstruction")):
    """curves: {family: [no, moderate, severe damage]}. One panel per family."""
    fig, axes = grid(len(curves), height=1.8, columns=4, sharey=True, sharex=True)
    for ax, (name, rows) in zip(axes, curves.items()):
        ax.plot(range(3), [r["mae_s"] for r in rows], color=BLUE, marker="o", ms=5)
        ax.set(xticks=range(3), xticklabels=("none", "moderate", "severe"), ylim=(0, None))
        ax.set_title(name.replace("/", ": ").replace("_", " ") + (" (never trained on)" if name in held_out else ""), fontsize=8)
    fig.supylabel("Mean absolute error (s)", fontsize=9, color=SOFT)
    return finish(fig, path, "Error under simulated damage from pass 5 on", tools)


def frontiers(records, truth, ends, mean_life, path):
    """Left: error when the least certain forecasts are withheld. Right: simulated cost against used life."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    rows = decisions.abstention(records, {e: v for t in truth.values() for e, v in t.items()})
    left.plot([100 * r["kept"] for r in rows], [r["mae_s"] for r in rows], color=BLUE, marker="o", ms=5)
    left.set(xlabel="Forecasts kept (%), most certain first", ylabel="Mean absolute error (s)", ylim=(0, None), title="Risk against coverage")
    table = decisions.compare(records, ends, mean_life)
    look = dict(fixed_age=(GREY, "s"), mean=(BLUE, "o"), quantile=(ORANGE, "^"), risk=(AQUA, "D"), wear=(YELLOW, "v"))
    for name in dict.fromkeys(k.split("/")[0] for k in table):
        c = [table[f"{name}/{r}"] for r in decisions.RATIOS]
        colour, marker = look[name]
        right.plot([100 * x["life_used"] for x in c], [x["cost_per_tool"] for x in c], color=colour, marker=marker, ms=6, lw=1,
                   label=name.replace("_", " "))
    right.set(xlabel="Tool life used (%)", ylabel="Cost per tool (planned replacement = 1)", ylim=(0, None),
              title=f"Simulated policies, unplanned end costs {', '.join(map(str, decisions.RATIOS))} times more (assumed)")
    right.legend(fontsize=8)
    return finish(fig, path, "Decisions (simulation, no plant costs)", len(records))


def every(folder, records, truth, wear_truth, traces, reference, names, scales, ends, mean_life, per_view, curves=None):
    """All figures for one arm. records: {tool: natural forecast} of tools the model never saw."""
    n, out = len(records), []
    error = lambda d: {u: float(np.mean([abs(m - truth[u][e]) for e, m in zip(p["events"], p["mean"]) if truth[u].get(e)]))  # noqa: E731
                       for u, p in d.items()}
    count = {}
    for u, trace in traces.items():
        k = [len({r for v in p.ancestry.values() for r in v}) for p in trace if p.query]
        count[u] = {i: float(np.mean([min(x, 3) == i for x in k])) for i in range(4)}
    out += [timeline(traces, folder / "01-timeline.png"), activation(count, folder / "02-activation.png"),
            paired(error(records), reference, names, folder / "03-paired-mae.png")]
    if all("wear" in p for p in records.values()):
        out.append(wear(records, wear_truth, folder / "04-wear.png"))
    photos = {u: [p.time for p in t if "I" in p.readings] for u, t in traces.items()}
    out += [posterior(records, photos, folder / "05-states.png"), revisions(records, folder / "06-revisions.png"),
            ribbons(records, truth, scales, folder / "07-intervals.png"),
            outage_calibration(robustness.table(per_view), folder / "08-outage-coverage.png", n)]
    if curves:
        out.append(severity(curves, folder / "09-damage.png", n))
    out.append(frontiers(records, truth, ends, mean_life, folder / "10-decisions.png"))
    return out
