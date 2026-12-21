"""
Refine NEB barriers screened with a cheap model (AIMNet2) at a higher level
(e.g. PBE0-D3BJ): relax both ends of the stored band, rerun the NEB from the
screening band (climbing image), optimise its highest image to the saddle
point with Sella (optional), and compare Ea and dE with the screening model's.
"""

import numpy as np

from arcskin.calculators import (ParallelBand, SpinEnvelope, model_name, own_copy,
                                 set_state)
from arcskin.neb import run_neb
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


def resample(images, n):
    """`n` interior images spaced evenly along a band (linear in between)."""
    X = np.array([im.positions for im in images]).reshape(len(images), -1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n + 2)[1:-1]
    out = []
    for x in np.column_stack([np.interp(t, s, X[:, j]) for j in range(X.shape[1])]):
        im = images[0].copy()
        im.positions = x.reshape(-1, 3)
        out.append(im)
    return out


def barrier(e_r, e_ts, e_p):
    """(Ea, dE); without a transition state Ea = max(dE, 0)."""
    dE = e_p - e_r
    return (max(dE, 0.0) if e_ts is None else e_ts - e_r), dE


def energy(atoms, calc, mults):
    """Energy on the lowest of the spin states `mults`."""
    a = set_state(atoms.copy(), int(atoms.info.get("charge", 0)), mults[0])
    a.calc = SpinEnvelope(calc, mults) if len(mults) > 1 else own_copy(calc)
    return a.get_potential_energy()


def refine_record(rec, calc, cheap, sella=True, n_images=None, fmax=0.1, steps=300,
                  ts_fmax=0.01, ts_steps=200, sp=None, threshold=50.0, log=print,
                  logfile=None):
    """Ea and dE (eV, from the reactant complex, as in the NEB) of one stored
    NEB record with `calc`, next to those of the screening model `cheap` at the
    stored geometries (which also gives the products' spin states). `log`
    reports each stage; `logfile` gets the optimizers' steps ('-': screen).
    n_images: interior NEB images (default: as many as the stored band).
    sp: calculator for single points at the optimised ends and transition state
    (e.g. a larger basis); Ea and dE are then those, Ea_opt / dE_opt `calc`'s."""
    images = [to_atoms(d) for d in rec["images"]]
    R, ts, P = stationary_points(rec)
    env = rec.get("spin_envelope") or [rec.get("mult") or R.info.get("mult", 1)]
    mult = lambda a: [a.info.get("mult") or env[0]] if len(env) == 1 else env  # noqa: E731
    band = SpinEnvelope(calc, env) if len(env) > 1 else calc
    charge = int(R.info.get("charge", 0))
    out = {"notes": []}
    log("single points with the screening model")
    out["Ea_screen"], out["dE_screen"] = barrier(
        *[None if a is None else energy(a, cheap, mult(a)) for a in (R, ts, P)])

    ends = [geometry_bonds(R), geometry_bonds(P)]
    log("relaxing the reactant end")
    relax(R, own_copy(band), logfile=logfile)
    frags = fragments(len(P), ends[1])
    log(f"relaxing the product end ({len(frags)} molecule(s), one at a time)")
    relax_fragments(P, frags, fragment_mults(P, frags, cheap), calc)
    set_state(P, charge, R.info.get("mult"))
    for side, a, b in (("reactant", R, ends[0]), ("product", P, ends[1])):
        if geometry_bonds(a) != b:
            out["notes"].append(f"{side} end changed its bonds on relaxation")

    n = n_images or len(images) - 2
    guess = images[1:-1] if n == len(images) - 2 else resample(images, n)
    guess = [set_state(im, charge, R.info.get("mult")) for im in guess]
    workers = ParallelBand(model_name(calc), env, n)  # every image at once
    log(f"NEB ({n} images in parallel, climbing image, fmax {fmax}, up to {steps} "
        f"steps), starting from the screening band")
    stats = {}
    try:
        images, E, Ea, dE = run_neb(R, P, workers, fmax=fmax, steps=steps,
                                    logfile=logfile, stats=stats, guess=guess)
        top = int(np.argmax(E))
        ts = images[top] if 0 < top < len(E) - 1 else None
        ts_mult = ts is not None and workers._cache[workers._key(ts)][2]
    finally:
        workers.close()
    out["Ea_neb"], out["dE"] = barrier(0.0, None if ts is None else float(Ea), float(dE))
    out["Ea"] = out["Ea_neb"]
    if not stats.get("converged"):
        out["notes"].append(f"NEB not converged in {steps} steps")
    log(f"NEB: Ea {out['Ea_neb']:.3f} eV, dE {out['dE']:.3f} eV"
        + ("" if stats.get("converged") else " (not converged)")
        + ("" if ts is not None else "; no maximum between the ends"))

    if ts is not None and sella:
        log("Sella: optimising the highest image to the saddle point, then its "
            "Hessian and a relaxation either way to check what it connects")
        new, res = refine_ts(ts, ts_mult, calc,
                             [geometry_bonds(images[0]), geometry_bonds(images[-1])],
                             threshold, ts_fmax, ts_steps, logfile=logfile)
        if new is None:
            out["notes"].append(f"transition state not refined ({res}); Ea from the NEB")
            log(f"Sella: {res}; keeping the NEB's Ea")
        else:
            ts, out["imag"] = new, abs(float(res["imag"][0]))
            out["Ea"] = float(ts.get_potential_energy() - images[0].info["energy"])
            log(f"Sella: Ea {out['Ea']:.3f} eV ({out['imag']:.0f}i cm-1)")
    out["Ea_opt"], out["dE_opt"] = out["Ea"], out["dE"]
    if sp is not None:
        log("single points: reactant end, transition state, product end")
        if ts is not None and "mult" not in ts.info:
            ts.info["mult"] = ts_mult
        out["Ea"], out["dE"] = barrier(*[None if a is None else energy(a, sp, mult(a))
                                         for a in (images[0], ts, images[-1])])
        log(f"single points: Ea {out['Ea']:.3f} eV, dE {out['dE']:.3f} eV")
    out["ts"] = None if ts is None else ts.todict()
    return out
