"""
Every geometry relaxation in arcskin, with any ASE calculator.

    from arcskin.calculators import get_calculator, set_state
    from arcskin.relaxation import relax, batch_relax
    calc = get_calculator()
    relax(set_state(atoms, charge=0, mult=2), calc)
    batch_relax(list_of_atoms, calc)      # many at once; much faster with AIMNet2

All of them relax in place. Structures carry their own charge and multiplicity
(calculators.set_state).
"""

from __future__ import annotations

import warnings

import numpy as np
from ase.data import covalent_radii
from ase.optimize import BFGS
from scipy.spatial.transform import Rotation

from arcskin.calculators import BandCalculator, can_batch, own_copy, set_state


def relax(atoms, calc, fmax=0.05, steps=200, optimizer=BFGS, logfile=None, **kw):
    """Relax with an ASE-style optimizer (kw: its other options, e.g.
    optimizer=Sella, order=1 for a saddle point). Returns atoms."""
    atoms.calc = calc
    optimizer(atoms, logfile=logfile, **kw).run(fmax=fmax, steps=steps)
    return atoms


def converged(atoms, fmax):
    return bool(np.linalg.norm(atoms.get_forces(), axis=1).max() < fmax)


def batch_relax(structures, calc, fmax=0.05, steps=200):
    """Relax many structures. With AIMNet2 their BFGS optimizers take each step
    together, with one model call per composition; other calculators relax them
    one by one. Returns structures."""
    if not can_batch(calc):
        for atoms in structures:
            relax(atoms, own_copy(calc), fmax, steps)
        return structures
    calc = BandCalculator(calc)
    for atoms in structures:
        atoms.calc = calc
    active = [(atoms, BFGS(atoms, logfile=None)) for atoms in structures]
    for _ in range(steps):
        calc.prefetch([atoms for atoms, _ in active])
        active = [(atoms, opt) for atoms, opt in active if not converged(atoms, fmax)]
        if not active:
            break
        for _, opt in active:
            opt.step()
    return structures


def _kabsch(P, Q):
    """Rigidly move P onto Q. Returns (moved P, rmsd)."""
    pc, qc = P.mean(0), Q.mean(0)
    if len(P) == 1:
        return Q.copy(), 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        R, _ = Rotation.align_vectors(Q - qc, P - pc)
    moved = R.apply(P - pc) + qc
    return moved, float(np.sqrt(((moved - Q) ** 2).sum(1).mean()))


def relax_fragments(atoms, frags, mults, calc, fmax=0.05, steps=200):
    """Relax each molecule on its own (in its own spin state) and put it back
    where it was (Kabsch), so molecules placed next to each other can't bond
    during the relaxation. A single fragment is just relaxed."""
    if len(frags) <= 1:
        return relax(atoms, calc, fmax, steps)
    subs = [set_state(atoms[idx], 0, m) for idx, m in zip(frags, mults)]
    for idx, sub in zip(frags, batch_relax(subs, calc, fmax, steps)):
        atoms.positions[idx] = _kabsch(sub.positions, atoms.positions[idx])[0]
    return atoms


def geometry_bonds(atoms, scale=1.25):
    """Bonds from distances: r_ij < scale * (r_cov_i + r_cov_j), to see what a
    relaxation did. scale must sit below make_endpoints' shift (1.5 by default)
    so the unrelaxed pre-complex is read as separate molecules."""
    rc = covalent_radii[atoms.numbers]
    d = atoms.get_all_distances()
    i, j = np.where(np.triu(d < scale * (rc[:, None] + rc[None, :]), 1))
    return {(int(a), int(b)) for a, b in zip(i, j)}
