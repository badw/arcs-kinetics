"""
Figures of a network search, from the database (energies in eV):

    profile  : energy profile of the mechanism `arcskin network` found, one
               level per flask state and one peak per step (and the refined
               barriers from `arcskin refine`, where there are any), each step
               drawn below the axis
    routes   : the same, behind it in grey every other route from the
               reactants to the products the usable steps allow
    network  : every species (drawn) and step, arrows coloured by Ea, the
               mechanism's steps highlighted, steps the search can't use dashed
    barriers : Ea of every usable step, screening model next to refined
"""

import math
from collections import Counter
from itertools import islice

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import AllChem, Draw  # noqa: E402
from sumo.plotting import sumo_base_style  # noqa: E402

from arcskin.cli import (WEAK_MAX, _fkey, all_steps, flask_steps, fmt_rxn,  # noqa: E402
                         loose_mol, parse_reaction, reasonable_steps, skeleton)
from arcskin.graph import reaction_graph, species_graph  # noqa: E402

plt.style.use(sumo_base_style)


def refined(db, st):
    """(Ea, dE) of a step from `arcskin refine` (latest), in the step's own
    direction, or None."""
    rs = [r for r in db.table("refined").all()
          if r["source"] == st["source"] and r["pathway"] == str(st["pathway"])]
    if not rs:
        return None
    Ea, dE = rs[-1]["Ea"], rs[-1]["dE"]
    return (max(Ea - dE, 0.0), -dE) if st.get("direction") == "reverse" else (Ea, dE)


def all_routes(db, reaction, model, max_ea, keep="best", cutoff=6, limit=200,
               max_states=5000):
    """Routes (lists of steps) from the reactants to the products with the steps
    a network search may use, at most `cutoff` steps long (at most `limit`)."""
    reac, prod = parse_reaction(reaction)
    start, goal = Counter(map(skeleton, reac)), Counter(map(skeleton, prod))
    steps = flask_steps(reasonable_steps(db, max_ea, keep, model=model,
                                         weak_max=WEAK_MAX, reverse=True), {})
    G, s0 = nx.MultiDiGraph(), _fkey(start)
    todo, seen = [s0], {s0}
    while todo and len(seen) < max_states:  # every reachable flask state
        sk = todo.pop()
        flask = Counter(dict(sk))
        for r, p, st in steps:
            if all(flask[x] >= v for x, v in r.items()):
                nk = _fkey(flask - r + p)
                G.add_edge(sk, nk, step=st)
                if nk not in seen:
                    seen.add(nk)
                    todo.append(nk)
    goals = [k for k in seen if all(dict(k).get(g, 0) >= v for g, v in goal.items())]
    paths = nx.all_simple_edge_paths(G, s0, goals, cutoff=cutoff) if goals else []
    return [[G.edges[e]["step"] for e in path] for path in islice(paths, limit)]


def mol_image(smiles, size=200):
    """RDKit drawing of a molecule (array), or None if it can't be read."""
    mol = Chem.MolFromSmiles(smiles) or loose_mol(smiles)
    return None if mol is None else np.asarray(Draw.MolToImage(mol, size=(size, size)))


def reaction_image(reactants, products, size=160):
    """RDKit drawing of reactants -> products (array), or None."""
    try:
        rxn = AllChem.ReactionFromSmarts(
            f"{'.'.join(reactants)}>>{'.'.join(products)}", useSmiles=True)
        return np.asarray(Draw.ReactionToImage(rxn, subImgSize=(size, size)))
    except Exception:
        return None


def _levels(ax, vals, colour, label=None, numbers=True, lw=2, **kw):
    """One energy profile: a level per state, a peak (Ea) per step."""
    level = 0.0
    for i, (Ea, dE) in enumerate(vals):
        x = 2 * i
        top, end = level + Ea, level + dE
        ax.plot([x - 0.3, x + 0.3], [level, level], color=colour, lw=lw, **kw)
        ax.plot([x + 0.3, x + 1, x + 1.7], [level, top, end], color=colour, ls="--",
                lw=lw / 2, label=label if i == 0 else None, **kw)
        ax.plot([x + 0.85, x + 1.15], [top, top], color=colour, lw=lw, **kw)
        if numbers:
            ax.annotate(f"{Ea:.2f}", (x + 1, top), textcoords="offset points",
                        xytext=(-14 if label != "refined" else 14, 4), ha="center",
                        fontsize=8, color=colour)
        level = end
    ax.plot([2 * len(vals) - 0.3, 2 * len(vals) + 0.3], [level, level], color=colour,
            lw=lw, **kw)


def profile(mech, path, db=None, label="screening", routes=()):
    """Reaction-coordinate diagram of a mechanism (steps repeated `times`), its
    refined barriers if every step has them, and other `routes` in grey, with
    each mechanism step drawn below the axis."""
    steps = [st for st in mech for _ in range(st.get("times", 1))]
    sig = lambda r: [(st["source"], str(st["pathway"]), st.get("direction")) for st in r]  # noqa: E731
    routes = [r for r in routes if sig(r) != sig(steps)]
    width = max([len(steps)] + [len(r) for r in routes])
    fig, ax = plt.subplots(figsize=(max(6, 2.2 * width), 5.5))
    for r in routes:
        _levels(ax, [(st["Ea"], st["dE"]) for st in r], "lightgrey", numbers=False,
                lw=1.2, zorder=1)
    _levels(ax, [(st["Ea"], st["dE"]) for st in steps], "tab:blue", label)
    ref = [refined(db, st) for st in steps] if db is not None else []
    if ref and all(ref):
        _levels(ax, ref, "tab:red", "refined")
    if routes:
        ax.plot([], [], color="lightgrey", label=f"other routes ({len(routes)})")
    ax.set_xticks([2 * i + 1 for i in range(len(steps))])
    ax.set_xticklabels([])
    for i, st in enumerate(steps):
        img = reaction_image(st["reactants"], st["products"])
        if img is None:
            ax.annotate(fmt_rxn(st["reactants"], st["products"]), (2 * i + 1, 0),
                        xycoords=("data", "axes fraction"), xytext=(0, -6),
                        textcoords="offset points", ha="center", va="top", fontsize=7)
            continue
        ax.add_artist(AnnotationBbox(
            OffsetImage(img, zoom=min(0.5, 1.9 * 72 / img.shape[1])), (2 * i + 1, 0),
            xycoords=("data", "axes fraction"), box_alignment=(0.5, 1.1),
            frameon=False, annotation_clip=False))
    ax.set_ylabel("energy relative to the start (eV)")
    ax.axhline(0, color="grey", lw=0.5)
    ax.legend(frameon=False)
    fig.subplots_adjust(bottom=0.15, left=0.12, right=0.97, top=0.97)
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
    style = dict(ax=ax, connectionstyle="arc3,rad=0.12", node_size=3500, arrowsize=12)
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
    for n, d in S.nodes(data=True):  # each species drawn, SMILES underneath
        img = mol_image(d["smiles"], 300)
        if img is not None:
            ax.add_artist(AnnotationBbox(OffsetImage(img, zoom=0.18), pos[n],
                                         bboxprops={"boxstyle": "round", "ec": "k"}))
        ax.annotate(d["smiles"], pos[n], textcoords="offset points",
                    xytext=(0, -32 if img is not None else 0), ha="center",
                    va="center", fontsize=6, bbox={"fc": "white", "ec": "none",
                                                   "alpha": 0.8, "pad": 0.5})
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
