"""
Reaction networks from the arcskin database as networkx graphs.

    from arcskin.graph import reaction_graph, species_graph, shortest_route
    G = reaction_graph("arcskin_db.json", max_ea=1.5)   # bipartite DiGraph
    S = species_graph(G)                                # species -> species
    shortest_route(S, "[N]=O", "[O]N=O")

reaction_graph: a bipartite DiGraph. Species nodes (id = connectivity key, so
O=[N+][O-] and [O]N=O are one node; attributes kind="species", smiles) and
reaction nodes (kind="reaction", Ea, dE, weight, reaction, source, direction).
Edges run reactant -> reaction -> product and carry `stoich` (how many of that
species) and `weight` (the reaction's weight on the reactant side, 0 on the
product side, so a path's length is the sum of its reactions' weights).

The steps are the ones the network search would use (arcskin.cli.all_steps):
same sanity checks, weak complexes, model filter, --steps choice and, with
reverse=True, each step's reverse with Ea_rev = Ea - dE and -dE.

weight = a * Ea + b * max(dE, 0)      (eV; non-negative, for shortest paths)
i.e. the barrier plus a penalty for going uphill. Pass weight=callable(Ea, dE)
for anything else, e.g. lambda Ea, dE: max(Ea, dE, 0) (effective barrier) or a
Boltzmann-style lambda Ea, dE: Ea / 0.1 (kT ~ 0.1 eV at 1200 K). Ea and dE
are kept on every reaction node and edge, so weights can also be recomputed
later without rebuilding.
"""

from __future__ import annotations

import math
from collections import Counter

import networkx as nx
from tinydb import TinyDB

from arcskin.cli import WEAK_MAX, all_steps, fmt_rxn, skeleton, spelling_score


def _weight_fn(a, b, weight):
    if callable(weight):
        return weight
    return lambda Ea, dE: a * Ea + b * max(dE, 0.0)


def reaction_graph(db, model="aimnet2nse", max_ea=math.inf, a=1.0, b=0.5,
                   weight=None, reverse=True, keep="best", weak_max=WEAK_MAX,
                   include_unusable=False):
    """Bipartite DiGraph (species <-> reactions) of the steps in the database.

    db: path to the TinyDB file, or an open TinyDB. model=None uses every
    model. max_ea: drop steps with a larger barrier (default: keep all).
    include_unusable: also add steps the search would reject (not sane, ...),
    as reaction nodes with usable=False and their `problem`.
    For the same reaction found several times, the lowest-weight one is kept."""
    db = TinyDB(db) if isinstance(db, str) else db
    wfn = _weight_fn(a, b, weight)
    best, spellings = {}, {}
    for st in all_steps(db, max_ea, keep=keep, model=model, weak_max=weak_max,
                        reverse=reverse):
        if st["problem"] and not include_unusable:
            continue
        try:
            Ea, dE = float(st["Ea"]), float(st["dE"])
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(Ea) and math.isfinite(dE)):
            continue
        r = Counter(skeleton(x) for x in st["reactants"])
        p = Counter(skeleton(x) for x in st["products"])
        if r == p:
            continue
        rid = (" + ".join(f"{n} {k}" if n > 1 else k for k, n in sorted(r.items()))
               + " -> " + " + ".join(f"{n} {k}" if n > 1 else k for k, n in sorted(p.items())))
        w = float(wfn(Ea, dE))
        usable = not st["problem"]
        old = best.get(rid)
        if old is None or (usable, -w) > (old[0]["usable"], -old[0]["weight"]):
            best[rid] = ({"kind": "reaction", "Ea": Ea, "dE": dE, "weight": w,
                          "usable": usable, "problem": st["problem"],
                          "reaction": fmt_rxn(st["reactants"], st["products"]),
                          "step_kind": st["kind"], "direction": st["direction"],
                          "source": f"{st['source']} #{st['pathway']}"}, r, p)
        for x in st["reactants"] + st["products"]:
            spellings.setdefault(skeleton(x), set()).add(x)

    G = nx.DiGraph()
    for k, options in spellings.items():
        G.add_node(k, kind="species", smiles=min(options, key=lambda x: (spelling_score(x), x)))
    for rid, (attrs, r, p) in best.items():
        G.add_node(rid, **attrs)
        for k, n in r.items():
            G.add_edge(k, rid, stoich=n, weight=attrs["weight"],
                       Ea=attrs["Ea"], dE=attrs["dE"])
        for k, n in p.items():
            G.add_edge(rid, k, stoich=n, weight=0.0)
    return G


def species_graph(G):
    """Species -> species DiGraph: an edge A -> C for every reaction with A
    among its reactants and C among its products (lowest weight kept), with
    the reaction's Ea, dE, weight and label. Loses which molecules react
    together; use the bipartite graph when that matters."""
    S = nx.DiGraph()
    for n, d in G.nodes(data=True):
        if d.get("kind") == "species":
            S.add_node(n, **d)
    for rid, d in G.nodes(data=True):
        if d.get("kind") != "reaction":
            continue
        for a in G.predecessors(rid):
            for c in G.successors(rid):
                if a == c:
                    continue
                if not S.has_edge(a, c) or d["weight"] < S[a][c]["weight"]:
                    S.add_edge(a, c, weight=d["weight"], Ea=d["Ea"], dE=d["dE"],
                               reaction=d["reaction"], usable=d["usable"])
    return S


def node_of(G, smiles):
    """Graph node for a SMILES, however it is spelt."""
    k = skeleton(smiles)
    if k not in G:
        raise KeyError(f"{smiles} is not in the graph")
    return k


def shortest_route(S, source, target, weight="weight"):
    """Lowest-weight path in a species graph: [(reaction, Ea, dE, weight)]."""
    path = nx.shortest_path(S, node_of(S, source), node_of(S, target), weight=weight)
    return [(S[u][v]["reaction"], S[u][v]["Ea"], S[u][v]["dE"], S[u][v]["weight"])
            for u, v in zip(path, path[1:])]
