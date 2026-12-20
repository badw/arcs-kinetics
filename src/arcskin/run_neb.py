from ase.build import minimize_rotation_and_translation
from ase.calculators.singlepoint import SinglePointCalculator
from ase.mep import NEB
import warnings
from ase.optimize import BFGS, FIRE
import numpy as np
import pandas as pd
from ase.utils import forcecurve
import tqdm

from arcskin.calculators import (DEFAULT_MODEL, BandCalculator, SpinEnvelope, can_batch,
                                 get_calculator, is_dft, is_open_shell, own_copy,
                                 set_state)
from arcskin.check_endpoints import expected_bonds, geometry_bonds
from arcskin.freq import (check as freq_check, fmt as fmt_freq, free_energy,
                          label_fragments, make_minimum, refine_ts as sella_ts)
from arcskin.make_neb_endpoints import _kabsch
from arcskin.spin import envelope_mults, fragment_mults, fragments, system_mult

def freq_report(images, E, fr_r, fr_p, m_r, m_p, charge, mult, calc, band_calc,
                overall, threshold=50.0, ts=None, temperature=298.15):
    """Frequencies and free energies of each reactant/product molecule (relaxed
    on its own, in its own spin state) and of the transition state: `ts`, the
    (atoms, check result) from refine_ts, else the band's highest interior image
    (band's own calculator). With them, relative to the separated reactants:

      dG : reaction free energy
      Ga : free energy of activation; max(dG, 0) without an interior maximum,
           None if the highest image isn't a transition state, or is where two
           spin states cross (a kink in the energy, not a saddle point)"""
    out = {"temperature": temperature}
    gibbs = {}
    for side, atoms, frags, mults, smiles in (
            ("reactants", images[0], fr_r, m_r, overall.get("reactants") or []),
            ("products", images[-1], fr_p, m_p, overall.get("products") or [])):
        rows = []
        for i, idx in enumerate(frags):
            sub = atoms[idx]
            if len(frags) == 1:
                set_state(sub, charge, mult)
            else:
                set_state(sub, 0, mults[i] if mults else None)
            relax(sub, calc, fmax=0.01)
            r = freq_check(sub, calc, threshold)
            r["G"] = free_energy(sub, sub.get_potential_energy(), r["freqs"],
                                 sub.info["mult"], temperature)
            r["smiles"] = label_fragments(atoms, frags, smiles)[i]
            r["mult"] = sub.info["mult"]
            rows.append(r)
        out[side] = rows
        # the charges of separate ions aren't known, so neither is their energy
        gibbs[side] = sum(r["G"] for r in rows) if mults or len(frags) == 1 else np.nan
    dG = gibbs["products"] - gibbs["reactants"]
    Ga = max(dG, 0.0)
    top = int(np.argmax(E))
    if 0 < top < len(images) - 1:
        refined = ts is not None
        if refined:
            atoms, r = ts
            r["atoms"] = atoms.todict()
            ts_mult = atoms.info["mult"]
        else:
            atoms = images[top].copy()
            r = freq_check(atoms, band_calc, threshold)
            ts_mult = images[top].info.get("band_mult", mult)
        crossing = not refined and len(
            {im.info.get("band_mult") for im in images[top - 1:top + 2]}) > 1
        Ga = np.nan
        if r["n_imag"] == 1 and not crossing:
            e = atoms.get_potential_energy() if refined else atoms.info["energy"]
            r["G"] = free_energy(atoms, e, r["freqs"], ts_mult, temperature, ts=True)
            Ga = r["G"] - gibbs["reactants"]
        r["image"], r["refined"] = top, refined
        r["verdict"] = ("spin states cross here (not a saddle point)" if crossing else
                        "transition state" if r["n_imag"] == 1 else
                        "no imaginary mode (not a saddle point)" if r["n_imag"] == 0
                        else f"{r['n_imag']} imaginary modes (higher-order saddle "
                             f"or unconverged band)")
        out["ts"] = r
    else:
        out["ts"] = {"verdict": "no interior maximum (barrierless / monotonic)",
                     "image": top, "n_imag": None, "imag": [], "freqs": []}
    out["Ga"], out["dG"] = (float(x) if np.isfinite(x) else None for x in (Ga, dG))
    return out


def no_interior_barrier(E, diff, kind, tol=0.02):
    """(Ea, dE, note) when a band has no maximum between its ends, else None.

    If the energy just rises to the product end (or falls from the start),
    there is no barrier beyond the reaction energy, and the band's Ea is only
    the energy of the packed product (or reactant) complex, which depends on
    how the molecules happen to be placed (two spellings of NO2 gave 1.61 and
    1.80 eV for 2 NO2 -> 2 NO + O2; the separated species give 1.16, expt.
    ~1.18). Then Ea = max(dE, 0) and dE = the reaction energy of the separated
    species (`diff`)."""
    try:
        d = float(diff)
    except (TypeError, ValueError):
        return None
    E = np.asarray(E, float)
    end = 0 if E[0] >= E[-1] else len(E) - 1
    top = end if E.max() - E[end] < tol else int(np.argmax(E))
    if not np.isfinite(d) or kind not in ("barrier", "unchecked") or 0 < top < len(E) - 1:
        return None
    return (max(d, 0.0), d,
            f"no maximum between the ends: Ea = reaction energy of the separated "
            f"species ({d:+.3f} eV), not the packed {'product' if top else 'reactant'} "
            f"end ({E[top]:+.3f} eV)")


def needs_envelope(m_r, m_p, mult, spin_ok):
    """Run the band on the lower of two spin states only where one fixed
    state can't describe it: a low-spin (singlet) band in which radicals form
    or recombine (aimnet2nse's singlet is closed-shell, e.g. N2O5 -> NO2 + NO3),
    or a spin-forbidden reaction (lets the band cross between surfaces).
    A band that fits one surface (O2(triplet) + H2 -> 2 OH on the triplet) stays
    on it, so images don't hop between states."""
    if not spin_ok:
        return True
    radicals = max(sum(m > 1 for m in m_r), sum(m > 1 for m in m_p))
    return mult == 1 and radicals >= 2


BAND_KEYS = ("converged", "Ea_iso", "Ea_rev_iso", "E_ts_iso", "well", "intermediates",
             "band_flags", "Ea_neb", "Ga", "dG")


def analyse_band(images, E, path, image_mults, converged, overall, tol=0.1):
    """Quality checks of a finished band (energies E relative to image 0, path
    the cumulative distance along it, in Å), and the barrier measured from the
    separated (isolated, relaxed) reactants and products:

      Ea_iso / Ea_rev_iso : highest image - sum of isolated reactant / product
                            energies (comparable between pathways, unlike Ea,
                            which starts from the packed reactant complex)
      well                : how far the band drops below its reactant end before
                            the barrier (a bound pre-reactive complex, or an
                            end that wasn't the lowest arrangement)
      intermediates       : interior minima lower than both ends: the band runs
                            through a stable intermediate (two steps in one)
      band_flags          : human-readable warnings"""
    E = np.asarray(E, float)
    x = np.asarray(path, float)
    top = int(np.argmax(E))
    flags = []
    out = {"converged": converged, "Ea_iso": None, "Ea_rev_iso": None, "E_ts_iso": None,
           "well": float(E[:top + 1].min()), "intermediates": [], "band_flags": flags}
    if converged is False:
        flags.append("band not converged")
    if out["well"] < -tol:
        flags.append(f"drops {-out['well']:.2f} eV below the reactant end before the "
                     f"barrier (bound complex; barrier from it is "
                     f"{E[top] - out['well']:.2f} eV)")
    for k in range(1, len(E) - 1):
        if E[k] < E[k - 1] and E[k] <= E[k + 1] and E[k] < min(E[0], E[-1]) - tol:
            # a barrier on both sides (a dip right after the reactant end is
            # the pre-reactive complex, reported as `well`)
            if E[:k].max() > max(E[0], E[k]) + tol and E[k + 1:].max() > E[k] + tol:
                out["intermediates"].append({"image": k, "E": float(E[k])})
    if out["intermediates"]:
        flags.append("intermediate(s) along the band at image(s) "
                     + ", ".join(f"{m['image']} ({m['E']:+.2f} eV)"
                                 for m in out["intermediates"])
                     + ": more than one elementary step; Ea is not a single barrier")
    gaps = np.diff(x)
    if len(gaps) and (gaps.min() < 0.05 or gaps.max() > 4 * max(np.median(gaps), 1e-3)):
        flags.append(f"uneven images (spacing {gaps.min():.2f}-{gaps.max():.2f} Å; "
                     f"try more --n-images)")
    if image_mults:
        hops = sum(a != b for a, b in zip(image_mults, image_mults[1:]))
        if hops > 1:
            flags.append(f"spin state changes {hops} times along the band")
    try:
        e_abs = np.array([im.info["energy"] for im in images], float)
        er = float(np.sum(overall["reactants_energies"]))
        ep = float(np.sum(overall["products_energies"]))
        if np.isfinite(er) and np.isfinite(ep):
            out["E_ts_iso"] = float(e_abs.max())
            out["Ea_iso"] = float(e_abs.max() - er)
            out["Ea_rev_iso"] = float(e_abs.max() - ep)
    except (KeyError, TypeError, ValueError):
        pass
    return out


MIN_PATH = 0.5  # Å; shorter bands mean the endpoints are (nearly) the same structure


def relax(atoms, calc, fmax=0.05, steps=200, logfile=None):
    """Optional endpoint relaxation. Note: loose complexes may drift apart."""
    atoms.calc = calc
    BFGS(atoms, logfile=logfile).run(fmax=fmax, steps=steps)
    return atoms


def relax_fragments(atoms, frags, mults, calc, fmax=0.05, steps=200):
    """Relax each molecule on its own (in its own spin state) and put it back
    where it was (Kabsch), so molecules placed next to each other can't bond
    during the relaxation. A single fragment is just relaxed."""
    if len(frags) <= 1:
        return relax(atoms, calc, fmax, steps)
    for idx, m in zip(frags, mults):
        sub = atoms[idx]
        set_state(sub, 0, m)
        relax(sub, calc, fmax, steps)
        atoms.positions[idx] = _kabsch(sub.positions, atoms.positions[idx])[0]
    return atoms


def endpoint_fragments(reac, reactant_smiles):
    """Molecules of each endpoint from the intended bonding (None if unknown)."""
    try:
        exp_r, exp_p = expected_bonds(reactant_smiles, reac)
    except Exception:
        return None, None
    return fragments(len(reac), exp_r), fragments(len(reac), exp_p)


class BatchedNEB(NEB):
    """NEB that hands all images to a batching calculator (one with
    `prefetch`, e.g. calculators.BandCalculator) before the usual per-image loop, so
    each optimisation step costs one model call instead of one per image."""

    def get_forces(self):
        calc = self.images[1].calc if len(self.images) > 2 else None
        if hasattr(calc, "prefetch"):
            calc.prefetch(self.images)
        return super().get_forces()


def run_neb(
    reac,
    prod,
    calc,
    n_images=8,
    fmax=0.05,
    steps=500,
    climb=True,
    method="idpp",
    trajectory=None,
    logfile="-",
    stats=None,
):
    """Interpolate (IDPP), relax the band, then switch on climbing image.
    `calc`: the calculator for all images (see own_copy). Returns (images, energies,
    barrier_fwd, dE)."""
    prod = prod.copy()
    minimize_rotation_and_translation(reac, prod)
    images = [reac.copy()] + [reac.copy() for _ in range(n_images)] + [prod]
    for im in images:
        im.calc = own_copy(calc)
    for im in (images[0], images[-1]):  # fixed: compute once, not at every step
        im.calc = SinglePointCalculator(im, energy=im.get_potential_energy(),
                                        forces=im.get_forces())
    neb = BatchedNEB(
        images, climb=False, allow_shared_calculator=True, method="improvedtangent"
    )
    neb.interpolate(method=method)
    opt = FIRE(neb, trajectory=trajectory, logfile=logfile)
    opt.run(fmax=max(fmax, 0.5) if climb else fmax, steps=steps)
    converged = True
    if climb:
        neb.climb = True
        converged = opt.run(fmax=fmax, steps=steps)
    if not converged:
        warnings.warn(f"NEB not converged to fmax={fmax} in {steps} steps")
    if stats is not None:
        stats["converged"] = bool(converged)
    if hasattr(calc, "prefetch"):
        calc.prefetch(images)
    for im in images:  # keep energy/forces with each image (for trajectories.json)
        im.info["energy"] = float(im.get_potential_energy())
        im.set_array("forces", np.array(im.get_forces()))
    E = np.array([im.info["energy"] for im in images])
    E -= E[0]
    return images, E, E.max(), E[-1]


def _bond_labels(atoms, bonds):
    sym = atoms.get_chemical_symbols()
    return ", ".join(f"{sym[i]}{i}-{sym[j]}{j}" for i, j in sorted(bonds))


def diagnose(reac, prod, reactant_smiles, path_length, scale=1.25):
    """Classify a finished NEB by comparing the bonding in the relaxed endpoints
    with the bonds the reactant/product SMILES say should be there.

    Returns (sane, kind, reason). kind is one of
      "barrier"      - both endpoints kept their bonding and the band has length
      "barrierless"  - the reactant complex relaxed straight into the products
      "unbound"      - the product complex fell apart back into the reactants
      "rearranged"   - an endpoint relaxed into some other species
      "collapsed"    - endpoints are the same structure for some other reason
      "unchecked"    - bonding could not be checked (missing endpoint info)
    """
    try:
        exp_r, exp_p = expected_bonds(reactant_smiles, reac)
    except Exception as e:  # e.g. endpoints built without formed/broken info
        sane = path_length > MIN_PATH
        return sane, "unchecked", f"bond check skipped ({e}); path {path_length:.2f} Å"
    got_r, got_p = geometry_bonds(reac, scale), geometry_bonds(prod, scale)

    if got_r == exp_p and got_r != exp_r:
        return (True, "barrierless",
                f"reactant complex relaxed directly into the products "
                f"(formed {_bond_labels(reac, exp_p - exp_r)}); no barrier")
    if got_p == exp_r and got_p != exp_p:
        return (False, "unbound",
                f"product complex fell apart into the reactants "
                f"(lost {_bond_labels(prod, exp_p - exp_r)}); product not a minimum")
    problems = []
    for name, atoms, got, exp in (("reactant", reac, got_r, exp_r),
                                  ("product", prod, got_p, exp_p)):
        if name == "reactant" and got > exp:
            problems.append(
                f"reactant complex reacted on relaxation "
                f"(+[{_bond_labels(atoms, got - exp)}]); barrier is from that "
                f"intermediate, not the separated reactants")
        elif got != exp:
            msg = f"{name} rearranged"
            if got - exp:
                msg += f" +[{_bond_labels(atoms, got - exp)}]"
            if exp - got:
                msg += f" -[{_bond_labels(atoms, exp - got)}]"
            problems.append(msg)
    if problems:
        return False, "rearranged", "; ".join(problems)
    if path_length <= MIN_PATH:
        return (False, "collapsed",
                f"endpoints almost identical (path {path_length:.2f} Å)")
    return True, "barrier", ""


def determine_best(results):
    new_results = {}
    for i in results:
        new_results[i] = {
            "Ea": results[i]["Ea"],
            "dE": results[i]["dE"],
            "reactants": results[i]["overall"]["reactants"],
            "products": results[i]["overall"]["products"],
            "reactants_energies": results[i]["overall"]["reactants_energies"],
            "products_energies": results[i]["overall"]["products_energies"],
            "diff": results[i]["overall"]["diff"],
            "images": results[i]["images"],
            "nebfit": results[i]["nebfit"],
            "sane": results[i]["sane"],
            "kind": results[i]["kind"],
            "reason": results[i]["reason"],
            "path_length": results[i]["path_length"],
            "mult": results[i].get("mult"),
            "spin_allowed": results[i].get("spin_allowed", True),
            "spin_envelope": results[i].get("spin_envelope"),
            "image_mults": results[i].get("image_mults"),
            "freq": results[i].get("freq"),
            **{k: results[i].get(k) for k in BAND_KEYS},
        }
    ranking = pd.DataFrame(new_results).T.sort_values(by=["Ea", "dE"], ascending=True)
    return ranking


def neb_pathway(v, calc, n_images=5, fmax=0.1, climb=False, steps=500,
                trajectory=None, logfile=None, separate_products=True,
                spin_envelope=True, freq=False, freq_threshold=50.0, batch=True,
                refine_ts=False, temperature=298.15):
    """Endpoint relaxation, NEB and checks for ONE pathway (see run_all);
    returns its result record."""
    reactants, products = v["reactants"], v["products"]
    charge = int(reactants.info.get("charge", 0))
    fr_r, fr_p = endpoint_fragments(reactants, v["overall"]["reactants"])
    if fr_r is None:
        fr_r = fr_p = [list(range(len(reactants)))]
    if charge == 0:
        m_r = fragment_mults(reactants, fr_r, calc)
        m_p = fragment_mults(products, fr_p, calc)
        mult, spin_ok = system_mult(m_r, m_p)
    else:  # charged: no per-fragment charges known, use lowest spin
        m_r = m_p = None
        mult, spin_ok = None, True
    set_state(reactants, charge, mult)
    set_state(products, charge, mult)
    mult = reactants.info["mult"]

    env = None
    if (spin_envelope and m_r is not None and is_open_shell(calc)
            and needs_envelope(m_r, m_p, mult, spin_ok)):
        env = envelope_mults(m_r, m_p)
        if len(env) < 2:
            env = None
    if batch and can_batch(calc):  # all images (and both states) in one call
        band_calc = BandCalculator(calc, env or [mult])
    elif env:
        band_calc = SpinEnvelope(calc, env)
    else:
        band_calc = calc
    # relax the reactant end on the same spin treatment as the band: two
    # radicals side by side relaxed on the closed-shell singlet end up
    # wherever the starting geometry sends them (so e.g. O=[N+][O-] and
    # [O]N=O gave different "reactant" energies and Ea 0.45-5.7 eV for the
    # same NO2 + NO2 step)
    reactants = relax(reactants, band_calc)
    if separate_products and m_p is not None:
        products = relax_fragments(products, fr_p, m_p, calc)
        set_state(products, charge, mult)  # back to the system's state
    else:
        products = relax(products, band_calc)
    pushed = []
    if freq and m_r is not None:
        # make every end molecule a true minimum before the band is run
        for side, atoms, frags, mults in (("reactants", reactants, fr_r, m_r),
                                          ("products", products, fr_p, m_p)):
            names = label_fragments(atoms, frags, v["overall"][side])
            for i, idx in enumerate(frags):
                sub = atoms[idx]
                set_state(sub, charge if len(frags) == 1 else 0,
                          mult if len(frags) == 1 else mults[i])
                _, n = make_minimum(sub, calc, freq_threshold)
                if n:
                    atoms.positions[idx] = _kabsch(sub.positions,
                                                   atoms.positions[idx])[0]
                    pushed.append(f"{names[i]} ({side[:-1]})")
        if pushed and len(fr_r) > 1:
            reactants = relax(reactants, band_calc)  # complex around the new shapes
        set_state(reactants, charge, mult)
        set_state(products, charge, mult)
    stats = {}
    images, E, Ea, dE = run_neb(
        reactants,
        products,
        band_calc,
        n_images=n_images,
        fmax=fmax,
        climb=climb,
        steps=steps,
        trajectory=trajectory,
        logfile=logfile,
        stats=stats,
    )
    fit = forcecurve.fit_images(images)
    path_length = float(np.max(fit.path))
    sane, kind, reason = diagnose(
        reactants, products, v["overall"]["reactants"], path_length
    )
    image_mults = None
    if env:
        image_mults = []
        for im in images:  # which state each image ended up on
            band_calc.get_potential_energy(im)
            image_mults.append(band_calc.mult)
            im.info["band_mult"] = band_calc.mult
    band = analyse_band(images, E, fit.path, image_mults, stats.get("converged"),
                        v["overall"])
    ts, top = None, int(np.argmax(E))
    if refine_ts and 0 < top < len(E) - 1:
        ts, res = sella_ts(images[top], image_mults[top] if env else mult, calc,
                           [geometry_bonds(images[0]), geometry_bonds(images[-1])],
                           freq_threshold)
        if ts is None:
            band["band_flags"].append(f"transition state not refined ({res}); "
                                      f"Ea is from the NEB")
        else:
            band["Ea_neb"], ts = Ea, (ts, res)
            shift = ts[0].get_potential_energy() - images[top].info["energy"]
            Ea += shift
            for k in ("E_ts_iso", "Ea_iso", "Ea_rev_iso"):
                if band[k] is not None:
                    band[k] += shift
    fix = no_interior_barrier(E, v["overall"].get("diff"), kind)
    if fix is not None:
        Ea, dE, note = fix
        band["Ea_iso"], band["Ea_rev_iso"] = Ea, max(-dE, 0.0)
        reason = (reason + "; " if reason else "") + note
    if not spin_ok:
        reason = (reason + "; " if reason else "") + (
            f"spin-forbidden: reactant spins {m_r} can't couple to the "
            f"same total as product spins {m_p} (run at mult {mult})")
    freq_res = None
    if freq:
        freq_res = freq_report(images, E, fr_r, fr_p, m_r, m_p, charge, mult,
                               calc, band_calc, v["overall"], freq_threshold, ts,
                               temperature)
        band["Ga"], band["dG"] = freq_res["Ga"], freq_res["dG"]
        freq_res["pushed_off_saddle"] = pushed
        bad = [f"{w} {x['smiles']} ({fmt_freq(x)})"
               for w in ("reactants", "products") for x in freq_res[w]
               if x["n_imag"]]
        if bad:
            sane = False
            reason = (reason + "; " if reason else "") + (
                "not a minimum: " + ", ".join(bad))
    if kind == "barrierless" and "diff" in v["overall"]:
        # both NEB endpoints are the product, so the band's dE is 0 by
        # construction; use the isolated-species reaction energy instead
        dE = float(v["overall"]["diff"])
        reason += f"; dE from isolated species ({dE:.3f} eV)"

    return {
        "nebfit": fit._asdict(),
        "images": [img.todict() for img in images],
        "E": E,
        "Ea": Ea,
        "dE": dE,
        "overall": v["overall"],
        "sane": sane,
        "kind": kind,
        "reason": reason,
        "path_length": path_length,
        "mult": mult,
        "spin_allowed": spin_ok,
        "spin_envelope": env,
        "image_mults": image_mults,
        "freq": freq_res,
        **band,
    }


_worker_calc = None


def _init_worker(model, threads=1):
    """Worker process: its own calculator."""
    global _worker_calc
    _worker_calc = get_calculator(model, threads)


def _neb_worker(k, v, opts):
    try:
        return k, neb_pathway(v, _worker_calc, **opts)
    except Exception as e:  # report it; don't take the other pathways down
        return k, failed_record(v, e)


def _without_calc(v):
    v = dict(v)
    for side in ("reactants", "products"):
        if hasattr(v.get(side), "copy"):
            v[side] = v[side].copy()  # Atoms.copy() drops the calculator
    return v


def failed_record(v, err):
    """Result record for a pathway whose NEB raised: sane=False,
    kind='failed', the error in `reason`, no energies. The other pathways
    carry on."""
    msg = f"NEB failed: {type(err).__name__}: {err}".strip()
    print(f"  {' + '.join(v['overall']['reactants'])} -> "
          f"{' + '.join(v['overall']['products'])}: {msg}")
    return {"nebfit": {}, "images": [], "E": [], "Ea": np.nan, "dE": np.nan,
            "overall": v["overall"], "sane": False, "kind": "failed", "reason": msg,
            "path_length": np.nan, "mult": None, "spin_allowed": True,
            "spin_envelope": None, "image_mults": None, "freq": None,
            "band_flags": [msg]}


def run_all(
    endpoints_dict: dict,
    calculator=None,
    n_images=5,
    fmax=0.1,
    climb=False,
    steps=500,
    trajectory=None,
    logfile=None,
    model=None,
    separate_products=True,
    spin_envelope=True,
    freq=False,
    freq_threshold=50.0,
    batch=True,
    refine_ts=False,
    temperature=298.15,
    n_procs=1,
    threads_per_proc=None,
):
    """NEB every pathway in endpoints_dict.

    batch: evaluate all images of the band (and both spin states, if used) in
    one AIMNet2 call per step (~10x faster than one call per image; same
    numbers). n_procs: run up to this many pathways at once, each in its own
    process (own calculator, threads_per_proc threads: by default 1, which is
    fastest for small molecules, or an even share of n_procs for DFT); needs
    calculator=None.

    model: model name (see arcskin.calculators) when no calculator is given.
    Spin: each molecule gets its ground multiplicity; the NEB runs at the lowest
    total spin both sides can reach (e.g. N2O2 + O2(triplet) -> 2 NO2 is a
    triplet NEB). separate_products: relax the product molecules one at a time,
    so products placed side by side can't bond to each other.
    spin_envelope: when the two lowest total spins both sides can reach differ
    (radicals involved), run the band on the lower of the two at each image
    (see calculators.SpinEnvelope); otherwise a bond breaking into two radicals is
    forced onto the closed-shell singlet and its energy is far too high.
    freq: also compute harmonic frequencies (arcskin.freq) of every reactant
    and product molecule and of the highest image. A molecule with an
    imaginary mode (|nu| > freq_threshold cm^-1) isn't a minimum, so the
    pathway is marked not sane; the highest image should have exactly one
    (a transition state), which is reported but doesn't change `sane`. Also gives
    the free energies Ga and dG at `temperature` (K) and 1 bar, relative to the
    separated reactants (see freq_report); Ea and dE stay electronic energies.
    refine_ts: optimise the highest image to the saddle point with Sella
    (freq.refine_ts); Ea is then that of the saddle point and Ea_neb the band's."""
    if not calculator:
        model = model or DEFAULT_MODEL
        print(f"running with {model}")
        calc = get_calculator(model)
    else:
        calc = calculator
    results = {}

    items = list(endpoints_dict.items())
    opts = dict(n_images=n_images, fmax=fmax, climb=climb, steps=steps,
                separate_products=separate_products, spin_envelope=spin_envelope,
                freq=freq, freq_threshold=freq_threshold, batch=batch,
                refine_ts=refine_ts, temperature=temperature)
    n = min(int(n_procs or 1), len(items)) if not calculator else 1
    if n > 1:  # pathways in parallel, one process (own calculator) each
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed

        threads = threads_per_proc or (int(n_procs) // n if is_dft(model) else 1)
        print(f"running {len(items)} NEB(s) in {n} processes")
        with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker,
                                 initargs=(model, threads)) as ex:
            # send copies without calculators (an attached calculator can't
            # be pickled; each worker has its own)
            futs = [ex.submit(_neb_worker, k, _without_calc(v), opts) for k, v in items]
            for fut in tqdm.tqdm(as_completed(futs), total=len(futs)):
                try:
                    k, rec = fut.result()
                except Exception as e:  # the worker process itself died
                    k = items[futs.index(fut)][0]
                    rec = failed_record(dict(items)[k], e)
                results[k] = rec
    else:
        for k, v in tqdm.tqdm(items):
            try:
                results[k] = neb_pathway(v, calc, trajectory=trajectory,
                                         logfile=logfile, **opts)
            except Exception as e:  # skip this pathway, keep going
                results[k] = failed_record(v, e)

    results = determine_best(results)

    return results
