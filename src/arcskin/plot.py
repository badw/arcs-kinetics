"""
Figures of a network search, from the database (energies in eV):

    profile  : energy profile of the mechanism `arcskin network` found, one
               level per flask state and one peak per step (and the refined
               barriers from `arcskin refine`, where there are any), the
               flask's contents drawn above each level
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


def flask_image(flask, size=90):
    """RDKit drawing of a flask's contents ({SMILES: count}) side by side, each
    with its count, or None if a species can't be read."""
    mols = [Chem.MolFromSmiles(x) or loose_mol(x) for x in flask]
    if None in mols:
        return None
    opts = Draw.MolDrawOptions()
    opts.fixedBondLength, opts.legendFontSize = 24, 20  # the same scale in every flask
    img = np.asarray(Draw.MolsToGridImage(
        mols, molsPerRow=len(mols), subImgSize=(size, size), drawOptions=opts,
        legends=[f"x {n}" if n > 1 else "" for n in flask.values()]))
    ink = np.argwhere(img[..., :3].min(-1) < 245)  # crop to the drawing
    (r0, c0), (r1, c1) = ink.min(0), ink.max(0)
    return img[max(r0 - 4, 0):r1 + 5, max(c0 - 4, 0):c1 + 5]


def flasks(start, steps):
    """The flask ({SMILES: count}) before the first step and after each one;
    species are matched by skeleton, named by the SMILES first seen."""
    name = {skeleton(x): x for x in start}
    flask, out = Counter(skeleton(x) for x in start), []
    out.append(dict(flask))
    for st in steps:
        for x in st["reactants"] + st["products"]:
            name.setdefault(skeleton(x), x)
        flask = (flask - Counter(map(skeleton, st["reactants"]))
                 + Counter(map(skeleton, st["products"])))
        out.append(dict(flask))
    return [{name[k]: n for k, n in sorted(f.items())} for f in out]


def _hump(x0, x1, y0, y1, n=30):
    """Half-cosine from (x0, y0) to (x1, y1): flat at both ends."""
    t = np.linspace(0, 1, n)
    return x0 + (x1 - x0) * t, y0 + (y1 - y0) * (1 - np.cos(np.pi * t)) / 2


def _levels(ax, vals, colour, label=None, numbers=True, lw=2, **kw):
    """One energy profile: a bar per flask state (at 0, 2, 4, ...) and a curve
    per step, rising to a peak marked ‡ with its Ea if the step has a barrier.
    Returns the flask states' levels."""
    level, dx, out = 0.0, 0.35, [0.0]
    for i, (Ea, dE) in enumerate(vals):
        x, top, end = 2 * i, level + Ea, level + dE
        ax.plot([x - dx, x + dx], [level, level], color=colour, lw=lw * 1.5,
                solid_capstyle="butt", **kw)
        if Ea > max(dE, 0.0) + 0.005:  # up to the transition state, then down
            xs, ys = map(np.concatenate, zip(_hump(x + dx, x + 1, level, top),
                                             _hump(x + 1, x + 2 - dx, top, end)))
            if numbers:
                right = label == "refined"  # screening left of the peak, refined right
                ax.annotate(f"‡ {Ea:.2f}", (x + 1, top), textcoords="offset points",
                            xytext=(4 if right else -4, 3), ha="left" if right else "right",
                            va="bottom", fontsize=8, color=colour)
        else:
            xs, ys = _hump(x + dx, x + 2 - dx, level, end)
        ax.plot(xs, ys, color=colour, lw=lw / 2, label=label if i == 0 else None, **kw)
        level = end
        out.append(end)
    x = 2 * len(vals)
    ax.plot([x - dx, x + dx], [level, level], color=colour, lw=lw * 1.5,
            solid_capstyle="butt", **kw)
    return out


def profile(mech, path, db=None, label="screening", routes=(), start=None):
    """Reaction-coordinate diagram of a mechanism (steps repeated `times`) from
    the flask `start` (default: the first step's reactants), its refined
    barriers if every step has them and other `routes` in grey; the flask's
    contents drawn above each level, each step a curve to the next
    level, its peak marked ‡ if it has a barrier."""
    steps = [st for st in mech for _ in range(st.get("times", 1))]
    sig = lambda r: [(st["source"], str(st["pathway"]), st.get("direction")) for st in r]  # noqa: E731
    routes = [r for r in routes if sig(r) != sig(steps)]
    width = max([len(steps)] + [len(r) for r in routes]) + 1  # flask states
    fig, ax = plt.subplots(figsize=(max(6, 2.6 * width), 6))
    for r in routes:
        _levels(ax, [(st["Ea"], st["dE"]) for st in r], "lightgrey", numbers=False,
                lw=1.2, zorder=1)
    ys = [_levels(ax, [(st["Ea"], st["dE"]) for st in steps], "tab:blue", label)]
    ref = [refined(db, st) for st in steps] if db is not None else []
    if ref and all(ref):
        ys.append(_levels(ax, ref, "tab:red", "refined"))
    tops = [max(y) for y in zip(*ys)]  # the higher line at each flask state
    if routes:
        ax.plot([], [], color="lightgrey", label=f"other routes ({len(routes)})")
    ax.plot([], [], " ", label="‡ transition state, Ea (eV)")
    ax.set_xlim(-0.6, 2 * (width - 1) + 0.6)
    ax.set_xticks([2 * i + 1 for i in range(len(steps))])
    ax.set_xticklabels([f"step {i + 1}" for i in range(len(steps))], fontsize=9)
    ax.tick_params(axis="x", length=0)
    # room above the highest level for its drawing (~a fifth of the axis)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, max(hi, (max(tops) - 0.22 * lo) / 0.78))
    slot = fig.get_figwidth() * 0.85 / width * 72  # points per flask state
    for i, f in enumerate(flasks(start or steps[0]["reactants"], steps)):
        img = flask_image(f)
        if img is None:
            ax.annotate(" + ".join(f"{n} {x}" if n > 1 else x for x, n in f.items()),
                        (2 * i, tops[i]), xytext=(0, 6), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7)
            continue
        ax.add_artist(AnnotationBbox(
            OffsetImage(img, zoom=min(0.6, 0.7 * slot / img.shape[1])), (2 * i, tops[i]),
            xybox=(0, 4), boxcoords="offset points", box_alignment=(0.5, 0),
            frameon=False, zorder=1.5))  # hides grey routes, under the mechanism
    ax.set_ylabel("energy relative to the start (eV)")
    ax.axhline(0, color="grey", lw=0.5)
    ax.legend(frameon=False, fontsize=9)
    fig.subplots_adjust(bottom=0.08, left=0.12, right=0.97, top=0.97)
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
