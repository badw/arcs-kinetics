"""
Figures of a network search, from the database (energies in eV):

    profile  : energy profile of the mechanism `arcskin network` found, one
               level per flask state and one peak per step (and the refined
               barriers from `arcskin refine`, where there are any)
    network  : every species and step, arrows coloured by Ea, the mechanism's
               steps highlighted, steps the search can't use dashed
    barriers : Ea of every usable step, screening model next to refined
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

from arcskin.cli import all_steps, fmt_rxn, skeleton  # noqa: E402
from arcskin.graph import reaction_graph, species_graph  # noqa: E402


def refined(db, st):
    """(Ea, dE) of a step from `arcskin refine` (latest), in the step's own
    direction, or None."""
    rs = [r for r in db.table("refined").all()
          if r["source"] == st["source"] and r["pathway"] == str(st["pathway"])]
    if not rs:
        return None
    Ea, dE = rs[-1]["Ea"], rs[-1]["dE"]
    return (max(Ea - dE, 0.0), -dE) if st.get("direction") == "reverse" else (Ea, dE)


def profile(mech, path, db=None, label="screening"):
    """Reaction-coordinate diagram of a mechanism (steps repeated `times`)."""
    steps = [st for st in mech for _ in range(st.get("times", 1))]
    series = [(label, [(st["Ea"], st["dE"]) for st in steps], "C0")]
    ref = [refined(db, st) for st in steps] if db is not None else []
    if ref and all(ref):
        series.append(("refined", ref, "C3"))
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(steps)), 4.5))
    for name, vals, c in series:
        level = 0.0
        for i, (Ea, dE) in enumerate(vals):
            x = 2 * i
            top, end = level + Ea, level + dE
            ax.plot([x - 0.3, x + 0.3], [level, level], c, lw=2)
            ax.plot([x + 0.3, x + 1, x + 1.7], [level, top, end], c, ls="--", lw=1,
                    label=name if i == 0 else None)
            ax.plot([x + 0.85, x + 1.15], [top, top], c, lw=2)
            ax.annotate(f"{Ea:.2f}", (x + 1, top), textcoords="offset points",
                        xytext=(-14 if c == "C0" else 14, 4), ha="center",
                        fontsize=8, color=c)
            level = end
        ax.plot([2 * len(vals) - 0.3, 2 * len(vals) + 0.3], [level, level], c, lw=2)
    ax.set_xticks([2 * i + 1 for i in range(len(steps))])
    ax.set_xticklabels([fmt_rxn(st["reactants"], st["products"]).replace(" -> ", "\n-> ")
                        for st in steps], fontsize=7)
    ax.set_ylabel("energy relative to the start (eV)")
    ax.axhline(0, color="grey", lw=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def network(db, path, model, max_ea, mech=None, keep="best", unusable=True):
    """Species graph of every step; arrows coloured by Ea (the mechanism's thick,
    unusable ones dashed grey). With a mechanism, only the species connected to
    it are drawn."""
    S = species_graph(reaction_graph(db, model=model, keep=keep,
                                     max_ea=math.inf if unusable else max_ea,
                                     include_unusable=unusable))
    used = {(skeleton(a), skeleton(c)) for st in mech or []
            for a in st["reactants"] for c in st["products"]}
    if used:
        keep_nodes = {n for c in nx.weakly_connected_components(S)
                      if c & {a for a, _ in used} for n in c}
        S = S.subgraph(keep_nodes).copy()
    pos = (nx.kamada_kawai_layout(S) if len(S) > 2 and nx.is_weakly_connected(S)
           else nx.spring_layout(S, seed=0))
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap, norm = plt.cm.viridis, plt.Normalize(0, max_ea)
    ok = {(u, v): d["usable"] and d["Ea"] <= max_ea for u, v, d in S.edges(data=True)}
    style = dict(ax=ax, connectionstyle="arc3,rad=0.12", node_size=1800, arrowsize=12)
    for u, v, d in S.edges(data=True):
        nx.draw_networkx_edges(
            S, pos, [(u, v)], edge_color=[cmap(norm(d["Ea"])) if ok[u, v] else "lightgrey"],
            width=4 if (u, v) in used else 1.3, style="solid" if ok[u, v] else "dashed",
            **style)
    for good, colour in ((True, "black"), (False, "grey")):
        nx.draw_networkx_edge_labels(
            S, pos, {(u, v): f"{d['Ea']:.2f}" for u, v, d in S.edges(data=True)
                     if ok[u, v] == good},
            ax=ax, font_size=7, font_color=colour, connectionstyle="arc3,rad=0.12",
            bbox={"fc": "white", "ec": "none", "alpha": 0.7, "pad": 0.5})
    nx.draw_networkx_labels(S, pos, {n: d["smiles"] for n, d in S.nodes(data=True)},
                            ax=ax, font_size=8,
                            bbox={"boxstyle": "round", "fc": "white", "ec": "k"})
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6,
                 label="Ea (eV)")
    ax.set_title(f"Ea of each step (eV); thick: mechanism; dashed grey: not usable "
                 f"(Ea > {max_ea} eV or failed checks)", fontsize=9)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def barriers(db, path, model, max_ea, keep="best", label="screening"):
    """Horizontal bars: Ea of every usable step (forward), refined alongside."""
    steps = [st for st in all_steps(db, max_ea, keep=keep, model=model)
             if not st["problem"]]
    steps.sort(key=lambda st: st["Ea"])
    ref = [refined(db, st) for st in steps]
    y = np.arange(len(steps))
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(steps) + 1)))
    ax.barh(y - 0.2, [st["Ea"] for st in steps], 0.4, label=label, color="C0")
    if any(ref):
        ax.barh(y + 0.2, [r[0] if r else np.nan for r in ref], 0.4, label="refined",
                color="C3")
    ax.set_yticks(y)
    ax.set_yticklabels([fmt_rxn(st["reactants"], st["products"]) for st in steps],
                       fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Ea (eV)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
