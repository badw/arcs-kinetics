"""
Refine NEB barriers screened with a cheap model (AIMNet2) at a higher level
(e.g. Skala DFT), starting from the stored geometries: the reactant end, the
transition state (the Sella-refined one if there is one, else the NEB's
highest image) and the product end.

    single points (default) : the higher level's energies at those geometries
    reoptimise              : relax both ends and re-optimise the transition
                              state with the higher level first
"""

import numpy as np

from arcskin.calculators import SpinEnvelope, own_copy, set_state
from arcskin.relaxation import geometry_bonds, relax, relax_fragments
from arcskin.spin import fragment_mults, fragments
from arcskin.trajectories import to_atoms
from arcskin.vibrations import refine_ts


def stationary_points(rec):
    """(reactant end, transition state or None, product end) of a stored NEB
    record; the transition state is None if the band has no interior maximum."""
    images = [to_atoms(d) for d in rec["images"]]
    top = int(np.argmax([im.info["energy"] for im in images]))
    ts = None
    if 0 < top < len(images) - 1:
        t = (rec.get("freq") or {}).get("ts") or {}
        if t.get("refined"):
            ts = to_atoms(t["atoms"])
        else:  # on the spin state the band was on there
            ts = images[top]
            ts.info["mult"] = ts.info.get("band_mult") or ts.info.get("mult")
    return images[0], ts, images[-1]


def barrier(e_r, e_ts, e_p):
    """(Ea, dE); without a transition state Ea = max(dE, 0)."""
    dE = e_p - e_r
    return (max(dE, 0.0) if e_ts is None else e_ts - e_r), dE


def energy(atoms, calc, mults):
    """Energy on the lowest of the spin states `mults`."""
    a = set_state(atoms.copy(), int(atoms.info.get("charge", 0)), mults[0])
    a.calc = SpinEnvelope(calc, mults) if len(mults) > 1 else own_copy(calc)
    return a.get_potential_energy()


def refine_record(rec, calc, cheap, reoptimise=False, threshold=50.0, log=print,
                  logfile=None):
    """Ea and dE (eV, from the reactant complex, as in the NEB) of one stored
    NEB record with `calc`, next to those of the screening model `cheap` at the
    stored geometries (which also gives the products' spin states when
    reoptimising). `log` reports each stage; `logfile` gets the optimizers'
    steps ('-' for the screen)."""
    R, ts, P = stationary_points(rec)
    env = rec.get("spin_envelope") or [rec.get("mult") or R.info.get("mult", 1)]
    mult = lambda a: [a.info.get("mult") or env[0]] if len(env) == 1 else env  # noqa: E731
    out = {"notes": []}
    names = ("reactant end", "transition state", "product end")
    log("single points with the screening model")
    out["Ea_screen"], out["dE_screen"] = barrier(
        *[None if a is None else energy(a, cheap, mult(a)) for a in (R, ts, P)])
    if reoptimise:
        ends = [geometry_bonds(R), geometry_bonds(P)]
        log("relaxing the reactant end")
        relax(R, SpinEnvelope(calc, env) if len(env) > 1 else own_copy(calc),
              logfile=logfile)
        frags = fragments(len(P), ends[1])
        charge = int(P.info.get("charge", 0))
        log(f"relaxing the product end ({len(frags)} molecule(s), one at a time)")
        relax_fragments(P, frags, fragment_mults(P, frags, cheap), calc)
        set_state(P, charge, R.info.get("mult"))
        for side, a, b in (("reactant", R, ends[0]), ("product", P, ends[1])):
            if geometry_bonds(a) != b:
                out["notes"].append(f"{side} end changed its bonds on relaxation")
        if ts is not None:
            log("re-optimising the transition state (Sella), then its Hessian "
                "and a relaxation either way to check what it connects")
            new, res = refine_ts(ts, ts.info.get("mult") or env[0], calc,
                                 [geometry_bonds(R), geometry_bonds(P)], threshold,
                                 logfile=logfile)
            if new is None:
                out["notes"].append(f"transition state not re-optimised ({res}); "
                                    f"single point at the screening one")
            else:
                ts, out["imag"] = new, abs(float(res["imag"][0]))
    e = []
    for name, a in zip(names, (R, ts, P)):
        if a is not None:
            log(f"single point: {name}")
        e.append(None if a is None else energy(a, calc, mult(a)))
    out["Ea"], out["dE"] = barrier(*e)
    out["ts"] = None if ts is None else ts.todict()
    return out
