"""
SMILES reaction -> aligned NEB endpoints -> ASE NEB with any calculator.

    from arcskin.neb import make_endpoints, run_all
    reac, prod = make_endpoints(["O=S(=O)=O", "O"], ["O=S(=O)(O)O"])
    run_all({0: {"reactants": reac, "products": prod, "overall": pathway}})

Endpoints: the approach (borrowed from autodE, reimplemented so autodE isn't needed):
  1. Atom mapping: find the smallest set of broken/formed bonds that makes the
     reactant graph isomorphic to the product graph, only trying bond types
     whose counts change (autode.bond_rearrangement.get_bond_rearrangs).
  2. Template: the side with fewer molecules (e.g. the single product of A+B->C)
     is embedded once. Each molecule on the other side is Kabsch-aligned onto its
     mapped atoms in the template, so its orientation already matches the end
     state and the interpolation doesn't drag atoms through each other.
  3. Rigid-body fit (cf. autode's translate_rotate_reactant / attack_cost):
     molecules are rotated/translated so bonds that change sit at a contact
     distance d_ij and no other inter-molecular pair is closer than that.
     d_ij is either
       shift="vdw"  : vdw_scale * (r_vdw_i + r_vdw_j)          (default)
       shift=<float>: shift * (r_cov_i + r_cov_j)               (old behaviour)
"""

import itertools
import warnings
from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd
import tqdm
from ase import Atoms
from ase.build import minimize_rotation_and_translation
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixBondLengths
from ase.data import covalent_radii
from ase.data.vdw import vdw_radii as _vdw_bondi
from ase.data.vdw_alvarez import vdw_radii as _vdw_alvarez
from ase.mep import NEB
from ase.optimize import FIRE
from ase.utils import forcecurve
from networkx.algorithms import isomorphism as iso
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from arcskin.calculators import (DEFAULT_MODEL, BandCalculator, SpinEnvelope, can_batch,
                                 get_calculator, is_dft, is_open_shell, own_copy,
                                 set_state)
from arcskin.relaxation import (_kabsch, converged, geometry_bonds, relax,
                                relax_fragments)
from arcskin.spin import envelope_mults, fragment_mults, fragments, system_mult
from arcskin.vibrations import (check as freq_check, fmt as fmt_freq, free_energy,
                                label_fragments, make_minimum, refine_ts as sella_ts)

RDLogger.DisableLog("rdApp.warning")


# --------------------------------------------------------------------------- #
# Radii / contact distances
# --------------------------------------------------------------------------- #
def vdw_radius(Z):
    """Bondi vdW radius (Å); falls back to Alvarez, then 2 x covalent radius."""
    Z = np.asarray(Z, int)
    r = np.asarray(_vdw_bondi, float)[Z]
    r = np.where(np.isnan(r), np.asarray(_vdw_alvarez, float)[Z], r)
    return np.where(np.isnan(r), 2.0 * covalent_radii[Z], r)


def contact_distance(Zi, Zj, shift="vdw", vdw_scale=1.0):
    """Target separation for a forming/breaking pair (vectorised over Zi, Zj)."""
    Zi, Zj = np.asarray(Zi, int), np.asarray(Zj, int)
    if isinstance(shift, str):
        if shift.lower() != "vdw":
            raise ValueError(f"shift must be a number or 'vdw', got {shift!r}")
        return vdw_scale * (vdw_radius(Zi) + vdw_radius(Zj))
    return float(shift) * (covalent_radii[Zi] + covalent_radii[Zj])


def vdw_shift(atoms, pairs, scale=1.0):
    """Equivalent covalent-radius shift for vdW contact (for reporting)."""
    Z = atoms.numbers
    return max(
        float(contact_distance(Z[i], Z[j], "vdw", scale))
        / (covalent_radii[Z[i]] + covalent_radii[Z[j]])
        for i, j in pairs
    )


# --------------------------------------------------------------------------- #
# Embedding
# --------------------------------------------------------------------------- #
def embed(smi, seed=42):
    """SMILES -> (Atoms, bonds). ETKDG + MMFF (UFF fallback); handles single atoms.
    atoms.info holds 'charge' and 'n_radicals'."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smi!r}")
    mol = Chem.AddHs(mol)
    if mol.GetNumAtoms() == 1:
        pos = np.zeros((1, 3))
    else:
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise RuntimeError(f"Embedding failed for {smi!r}")
        try:
            if AllChem.MMFFHasAllMoleculeParams(mol):
                AllChem.MMFFOptimizeMolecule(mol)
            else:
                AllChem.UFFOptimizeMolecule(mol)
        except Exception:
            pass  # keep the ETKDG geometry
        pos = mol.GetConformer().GetPositions()
    atoms = Atoms([a.GetSymbol() for a in mol.GetAtoms()], positions=pos)
    atoms.positions -= atoms.get_center_of_mass()
    atoms.info.update(
        charge=Chem.GetFormalCharge(mol),
        n_radicals=sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms()),
    )
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    return atoms, bonds


def conformers(smi, n=10, seed=42):
    """List of position arrays (same atom order as `embed`) for n conformers."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smi))
    if mol.GetNumAtoms() == 1 or n <= 1:
        return [embed(smi, seed)[0].positions]
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    ids = list(AllChem.EmbedMultipleConfs(mol, n, params))
    if not ids:
        return [embed(smi, seed)[0].positions]
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMoleculeConfs(mol)
        else:
            AllChem.UFFOptimizeMoleculeConfs(mol)
    except Exception:
        pass
    return [mol.GetConformer(i).GetPositions() for i in ids]


def smiles_to_atoms(smi, seed=42, return_charge=True):
    """Your original helper, kept for compatibility."""
    atoms, _ = embed(smi, seed)
    return (atoms, atoms.info["charge"]) if return_charge else atoms


def _side(smiles, seed=42):
    """Embed and concatenate molecules -> (Atoms, nx.Graph, list of index arrays)."""
    atoms, frags, G = Atoms(), [], nx.Graph()
    charge = n_rad = 0
    for smi in smiles:
        a, bonds = embed(smi, seed)
        n0 = len(atoms)
        frags.append(np.arange(n0, n0 + len(a)))
        G.add_nodes_from((n0 + i, {"Z": z}) for i, z in enumerate(a.numbers))
        G.add_edges_from((n0 + i, n0 + j) for i, j in bonds)
        charge += a.info["charge"]
        n_rad += a.info["n_radicals"]
        atoms += a
    # lowest spin consistent with the electron count; override if needed
    mult = (int(atoms.numbers.sum()) - charge) % 2 + 1
    atoms.info.update(charge=charge, mult=mult, n_radicals=n_rad, smiles=list(smiles))
    return atoms, G, frags


# --------------------------------------------------------------------------- #
# Atom mapping (autodE-style bond rearrangement search)
# --------------------------------------------------------------------------- #
def _btype(G, i, j):
    return tuple(sorted((G.nodes[i]["Z"], G.nodes[j]["Z"])))


def _signature(G):
    return Counter((G.nodes[n]["Z"], d) for n, d in G.degree())


def find_rearrangements(G_r, G_p, max_extra=1, skip_identity=False):
    """Yield (fbonds, bbonds, GraphMatcher), fewest bond changes first.
    Only bond *types* whose counts change are tried; `max_extra` additionally
    allows that many break+form pairs of an unchanged type (e.g. H transfers).
    skip_identity drops the 'no bonds change' answer (e.g. H + H2 -> H2 + H)."""
    if sorted(nx.get_node_attributes(G_r, "Z").values()) != sorted(
        nx.get_node_attributes(G_p, "Z").values()
    ):
        raise ValueError("Reactants and products don't have the same atoms")
    cr = Counter(_btype(G_r, *e) for e in G_r.edges)
    cp = Counter(_btype(G_p, *e) for e in G_p.edges)
    form0, break0 = cp - cr, cr - cp

    bonds_by_type, pairs_by_type = {}, {}
    for e in G_r.edges:
        bonds_by_type.setdefault(_btype(G_r, *e), []).append(e)
    for i, j in itertools.combinations(G_r.nodes, 2):
        if not G_r.has_edge(i, j):
            pairs_by_type.setdefault(_btype(G_r, i, j), []).append((i, j))

    def choose(pool, need):
        per = [
            list(itertools.combinations(pool.get(t, []), k)) for t, k in need.items()
        ]
        for combo in itertools.product(*per):
            yield [b for c in combo for b in c]

    sig_p, nm = _signature(G_p), iso.categorical_node_match("Z", None)
    for n_extra in range(max_extra + 1):
        extras = (
            [Counter()]
            if n_extra == 0
            else [
                Counter(c) for c in itertools.combinations_with_replacement(cr, n_extra)
            ]
        )
        for ex in extras:
            for bb in choose(bonds_by_type, break0 + ex):
                for fb in choose(pairs_by_type, form0 + ex):
                    if skip_identity and not (bb or fb):
                        continue
                    G = G_r.copy()
                    G.remove_edges_from(bb)
                    G.add_edges_from(fb)
                    if _signature(G) != sig_p:
                        continue
                    gm = iso.GraphMatcher(G_p, G, node_match=nm)
                    if gm.is_isomorphic():
                        yield fb, bb, gm


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _apply(x, pos, frags):
    out = pos.copy()
    for k, idx in enumerate(frags):
        c = pos[idx].mean(0)
        out[idx] = (
            Rotation.from_rotvec(x[6 * k : 6 * k + 3]).apply(pos[idx] - c)
            + c
            + x[6 * k + 3 : 6 * k + 6]
        )
    return out


def rigid_fit(
    atoms,
    frags,
    targets,
    ref=None,
    shift="vdw",
    vdw_scale=1.0,
    w_ref=0.01,
    n_starts=10,
    seed=0,
):
    """Rotate/translate each molecule (rigidly) to minimise
        Σ_targets (r_ij - d_ij)^2 + 10 Σ_inter max(0, r_min - r_ij)^2 + w_ref Σ |x - ref|^2
    with d_ij = r_min = contact_distance(Z_i, Z_j, shift, vdw_scale)
    (r_min >= 2 Å for non-target pairs)."""
    pos, Z = atoms.positions, atoms.numbers
    fid = np.empty(len(atoms), int)
    for k, idx in enumerate(frags):
        fid[idx] = k
    tset = {tuple(sorted(map(int, t))) for t in targets}
    ti = np.array([t[0] for t in tset], int)
    tj = np.array([t[1] for t in tset], int)
    td = contact_distance(Z[ti], Z[tj], shift, vdw_scale)
    pr = [
        (i, j)
        for i, j in itertools.combinations(range(len(atoms)), 2)
        if fid[i] != fid[j] and (i, j) not in tset
    ]
    ri, rj = (np.array(a, int) for a in zip(*pr)) if pr else (np.array([], int),) * 2
    rmin = np.maximum(contact_distance(Z[ri], Z[rj], shift, vdw_scale), 2.0)

    def cost(x):
        X = _apply(x, pos, frags)
        c = ((np.linalg.norm(X[ti] - X[tj], axis=1) - td) ** 2).sum()
        c += (
            10
            * (
                np.clip(rmin - np.linalg.norm(X[ri] - X[rj], axis=1), 0, None) ** 2
            ).sum()
        )
        if ref is not None:
            c += w_ref * ((X - ref) ** 2).sum()
        return c

    rng = np.random.default_rng(seed)
    starts = [np.zeros(6 * len(frags))] if ref is not None else []
    if ref is None:  # random orientations, molecules spread out on a sphere
        size = [
            np.ptp(pos[idx], axis=0).max() if len(idx) > 1 else 1.0 for idx in frags
        ]
        for _ in range(n_starts):
            x = np.zeros(6 * len(frags))
            for k in range(1, len(frags)):
                v = rng.normal(size=3)
                x[6 * k : 6 * k + 3] = Rotation.random(random_state=rng).as_rotvec()
                x[6 * k + 3 : 6 * k + 6] = (
                    v / np.linalg.norm(v) * (size[0] + size[k]) / 2 + 2
                )
            starts.append(x)
    best = min(
        (minimize(cost, x0, method="L-BFGS-B") for x0 in starts), key=lambda r: r.fun
    )
    out = atoms.copy()
    out.positions = _apply(best.x, pos, frags)
    return out, best.fun


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
def make_endpoints(
    reactants,
    products,
    shift="vdw",
    vdw_scale=1.0,
    seed=42,
    n_confs=10,
    max_isomorphisms=500,
    verbose=True,
):
    """Build (reactant_complex, product_complex) Atoms with identical atom order,
    positioned/rotated consistently for NEB.

    shift : "vdw" (default) puts forming/breaking pairs at
            vdw_scale * (r_vdw_i + r_vdw_j), i.e. van der Waals contact;
            a float gives the old shift * (r_cov_i + r_cov_j).
    Info dicts hold charge, mult, the formed/broken bonds (reactant indices) and
    the target distance of each changed pair ('contact')."""
    R, G_r, fr_r = _side(reactants, seed)
    P, G_p, fr_p = _side(products, seed)
    try:
        fb, bb, gm = next(
            find_rearrangements(G_r, G_p, skip_identity=len(fr_r) + len(fr_p) > 2)
        )
    except StopIteration:
        raise RuntimeError("No bond rearrangement found (try max_extra=2)") from None
    fit = dict(shift=shift, vdw_scale=vdw_scale)

    # template = side with fewer molecules (products on a tie)
    prod_is_tmpl = len(fr_p) <= len(fr_r)
    T, fr_t, O, fr_o = (P, fr_p, R, fr_r) if prod_is_tmpl else (R, fr_r, P, fr_p)
    G_o = G_r if prod_is_tmpl else G_p
    G_t = G_p if prod_is_tmpl else G_r

    # changed bonds, in template indices, for the template's own rigid fit
    def to_tmap(m):  # GraphMatcher mapping is product -> rearranged reactant
        inv = {r: p for p, r in m.items()}
        n = len(R)
        return (
            np.array([inv[i] for i in range(n)])
            if prod_is_tmpl
            else np.array([m[i] for i in range(n)])
        )

    # template geometry (only needs fitting if it has >1 molecule)
    m0 = to_tmap(gm.mapping)
    if len(fr_t) > 1:
        t_targets = [
            (m0[i], m0[j]) for i, j in G_o.edges if not G_t.has_edge(m0[i], m0[j])
        ]
        T, _ = rigid_fit(T, fr_t, t_targets, **fit)

    # pick the symmetry-equivalent mapping + conformer of each molecule on the
    # other side that best overlays the template (e.g. s-cis butadiene for D-A)
    confs = [conformers(s, n_confs, seed) for s in O.info["smiles"]]
    maps = [
        to_tmap(m) for m in itertools.islice(gm.isomorphisms_iter(), max_isomorphisms)
    ]

    def best_confs(tm):
        out = []
        for idx, cs in zip(fr_o, confs):
            fits = [_kabsch(c, T.positions[tm[idx]]) for c in cs]
            out.append(min(fits, key=lambda f: f[1]))
        return out

    tmap = min(maps, key=lambda tm: sum(r for _, r in best_confs(tm)))
    ref = T.positions[tmap]
    O = O.copy()
    for idx, (moved, _) in zip(fr_o, best_confs(tmap)):
        O.positions[idx] = moved

    # then separate the molecules rigidly
    o_targets = [
        (i, j)
        for i, j in itertools.combinations(range(len(O)), 2)
        if G_t.has_edge(tmap[i], tmap[j]) and not G_o.has_edge(i, j)
    ]
    O, _ = rigid_fit(O, fr_o, o_targets, ref=ref, **fit)

    # put both in reactant atom order
    if prod_is_tmpl:
        reac, prod = O, T[tmap]
    else:
        inv = np.argsort(tmap)
        reac, prod = T, O[inv]
    prod.info = dict(P.info)
    reac.positions -= reac.get_center_of_mass()
    minimize_rotation_and_translation(reac, prod)

    Z = reac.numbers
    contact = {
        "-".join(map(str, b)): float(contact_distance(Z[b[0]], Z[b[1]], **fit))
        for b in list(fb) + list(bb)
    }
    for a in (reac, prod):
        a.info.update(
            formed=[tuple(map(int, b)) for b in fb],
            broken=[tuple(map(int, b)) for b in bb],
            shift=shift,
            vdw_scale=vdw_scale,
            contact=contact,
        )
    if verbose:
        sym = reac.get_chemical_symbols()
        lab = lambda b: f"{sym[b[0]]}{b[0]}-{sym[b[1]]}{b[1]}"
        d_r = {lab(b): f"{reac.get_distance(*b):.2f}" for b in fb}
        d_p = {lab(b): f"{prod.get_distance(*b):.2f}" for b in bb}
        print(
            f"{' + '.join(reactants)} -> {' + '.join(products)} | "
            f"form: {[lab(b) for b in fb]}  break: {[lab(b) for b in bb]}\n"
            f"  shift={shift!r}"
            + (f" (x{vdw_scale})" if shift == "vdw" else "")
            + f" | forming in reactant (Å): {d_r} | breaking in product (Å): {d_p}"
        )
    return reac, prod


def expected_bonds(reactant_smiles, reac):
    """(reactant bonds, product bonds), both in the endpoints' (reactant) atom order.
    Uses the SMILES graph, not the geometry, plus the formed/broken bonds that
    make_endpoints stored in atoms.info."""
    _, G_r, _ = _side(reactant_smiles)
    rb = {tuple(sorted(map(int, e))) for e in G_r.edges}
    formed = {tuple(sorted(b)) for b in reac.info["formed"]}
    broken = {tuple(sorted(b)) for b in reac.info["broken"]}
    return rb, (rb - broken) | formed


def closest_contact(atoms, bonds):
    """Smallest r_ij / (r_cov_i + r_cov_j) between atoms in different molecules
    (molecules defined by `bonds`). inf if there is only one molecule."""
    frags = fragments(len(atoms), bonds)
    if len(frags) < 2:
        return np.inf, None
    fid = np.empty(len(atoms), int)
    for k, f in enumerate(frags):
        fid[f] = k
    rc = covalent_radii[atoms.numbers]
    ratio = atoms.get_all_distances() / (rc[:, None] + rc[None, :])
    ratio[fid[:, None] == fid[None, :]] = np.inf
    i, j = np.unravel_index(np.argmin(ratio), ratio.shape)
    return float(ratio[i, j]), (int(min(i, j)), int(max(i, j)))


# --------------------------------------------------------------------------- #
# Endpoint checks: relax each endpoint with the calculator for the NEB and compare
# its bonds with those of the SMILES. If the reactant complex reacts (or the product
# complex falls apart), it isn't a minimum of the intended species and the NEB
# barrier is meaningless.
#
#     reac, prod, report = make_checked_endpoints(
#         ["[SH]", "N(=O)[O]"], ["N=O", "O=S"], lambda atoms: get_calculator())
# --------------------------------------------------------------------------- #
def relax_copy(atoms, calc_factory, fmax=0.05, steps=300, fix_pairs=(), logfile=None):
    """Relax a copy. fix_pairs: atom pairs whose distance is frozen (e.g. the
    reacting bonds, to keep a pre-complex apart while everything else relaxes)."""
    a = atoms.copy()
    a.info = dict(atoms.info)
    calc = a.calc = calc_factory(a)
    if fix_pairs:
        a.set_constraint(FixBondLengths([list(p) for p in fix_pairs]))
    e0 = a.get_potential_energy()
    relax(a, calc, fmax, steps, logfile=logfile)
    ok = converged(a, fmax)
    a.set_constraint()
    return a, e0, a.get_potential_energy(), ok


def check_endpoint(
    atoms,
    expected,
    calc_factory,
    scale=1.25,
    fix_pairs=(),
    min_contact=None,
    **relax_kw,
):
    """Relax `atoms` and compare its connectivity with `expected` (set of bonds).

    Returns a dict:
      ok          - True if the relaxed graph equals the expected graph
      extra       - bonds present after relaxation but not expected (e.g. the
                    reactants have already reacted -> shift too small)
      missing     - expected bonds that are gone after relaxation
      start_extra - extra bonds already present *before* relaxation
      contact     - closest inter-molecular r / (r_cov_i + r_cov_j) after relaxing
      dE          - E(relaxed) - E(unrelaxed)
      rmsd        - displacement of the relaxation (Å)
      relaxed     - the relaxed Atoms
    If min_contact is given, ok also requires contact >= min_contact."""
    expected = {tuple(sorted(b)) for b in expected}
    start = geometry_bonds(atoms, scale)
    try:
        relaxed, e0, e1, conv = relax_copy(
            atoms, calc_factory, fix_pairs=fix_pairs, **relax_kw
        )
    except Exception as exc:  # SCF failure etc. -> count as a failed endpoint
        return dict(
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            extra=[],
            missing=[],
            start_extra=sorted(start - expected),
            contact=np.nan,
            contact_pair=None,
            dE=np.nan,
            rmsd=np.nan,
            converged=False,
            energy=np.nan,
            relaxed=None,
        )
    got = geometry_bonds(relaxed, scale)
    contact, pair = closest_contact(relaxed, expected)
    ok = got == expected and (min_contact is None or contact >= min_contact)
    return dict(
        ok=ok,
        extra=sorted(got - expected),
        missing=sorted(expected - got),
        start_extra=sorted(start - expected),
        contact=contact,
        contact_pair=pair,
        dE=e1 - e0,
        rmsd=float(np.sqrt(((relaxed.positions - atoms.positions) ** 2).sum(1).mean())),
        converged=conv,
        energy=e1,
        relaxed=relaxed,
    )


def check_endpoints(
    reac,
    prod,
    reactant_smiles,
    calc_factory,
    scale=1.25,
    freeze_reacting=False,
    verbose=True,
    **kw,
):
    """Check both endpoints. freeze_reacting=True holds the forming bonds (reactant
    side) and breaking bonds (product side) at their starting length, so you only
    test that each molecule is sensible, not whether the complex is a minimum.
    Use that for barrierless associations (radical + radical), which will always
    collapse in a free relaxation."""
    rb, pb = expected_bonds(reactant_smiles, reac)
    formed, broken = reac.info["formed"], reac.info["broken"]
    out = {}
    for name, atoms, exp, fix in (
        ("reactants", reac, rb, formed),
        ("products", prod, pb, broken),
    ):
        out[name] = check_endpoint(
            atoms,
            exp,
            calc_factory,
            scale,
            fix_pairs=fix if freeze_reacting else (),
            **kw,
        )
    out["ok"] = out["reactants"]["ok"] and out["products"]["ok"]
    if verbose:
        sym = reac.get_chemical_symbols()
        lab = lambda bs: [f"{sym[i]}{i}-{sym[j]}{j}" for i, j in bs]
        for name in ("reactants", "products"):
            r = out[name]
            if "error" in r:
                print(f"  FAIL {name:9s} calculator error: {r['error']}")
                continue
            flag = "OK  " if r["ok"] else "FAIL"
            msg = (
                f"  {flag} {name:9s} dE={r['dE']:+7.3f} eV  rmsd={r['rmsd']:.2f} Å  "
                f"closest contact={r['contact']:.2f}×Σr_cov"
            )
            if r["extra"]:
                msg += f"  new bonds: {lab(r['extra'])}"
            if r["missing"]:
                msg += f"  lost bonds: {lab(r['missing'])}"
            if r["start_extra"]:
                msg += f"  (already bonded before relaxing: {lab(r['start_extra'])})"
            if not r["converged"]:
                msg += "  [not converged]"
            print(msg)
    return out


def make_checked_endpoints(
    reactants,
    products,
    calc_factory,
    shifts=(1.5, 2.0, 2.5, 3.0),
    scale=1.25,
    freeze_reacting=False,
    relax_endpoints=True,
    verbose=True,
    check_kw=None,
    **endpoint_kw,
):
    """Try make_endpoints with increasing shift until both relaxed endpoints keep
    the intended connectivity. Returns (reac, prod, report). If relax_endpoints,
    the relaxed geometries are returned (re-aligned), which is what you want for
    the NEB anyway. freeze_reacting: False (free relaxation), True (reacting bonds
    held fixed) or "fallback" (try free first, then frozen; report["frozen"] says
    which one passed). Raises RuntimeError if nothing works (err.report has all
    attempts)."""
    tried = {}
    modes = [freeze_reacting] if freeze_reacting != "fallback" else [False, True]
    for s, frz in ((s, f) for f in modes for s in shifts):
        reac, prod = make_endpoints(
            reactants, products, shift=s, verbose=False, **endpoint_kw
        )
        if verbose:
            print(f"shift={s}" + ("  (reacting bonds frozen)" if frz else ""))
        rep = check_endpoints(
            reac,
            prod,
            reactants,
            calc_factory,
            scale=scale,
            freeze_reacting=frz,
            verbose=verbose,
            **(check_kw or {}),
        )
        rep["frozen"] = frz
        tried[(s, frz)] = rep
        if rep["ok"]:
            if relax_endpoints:
                r, p = rep["reactants"]["relaxed"], rep["products"]["relaxed"]
                for a, ref in ((r, reac), (p, prod)):
                    a.calc = None
                    a.info = dict(ref.info)
                minimize_rotation_and_translation(r, p)
                reac, prod = r, p
            rep["shift"] = s
            return reac, prod, rep
    err = RuntimeError(
        f"No shift in {shifts} gave stable endpoints for {reactants} -> {products}"
    )
    err.report = tried
    raise err


# --------------------------------------------------------------------------- #
# NEB
# --------------------------------------------------------------------------- #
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
    guess=None,
):
    """Interpolate (IDPP), relax the band, then switch on climbing image.
    `calc`: the calculator for all images (see own_copy). `guess`: interior
    images to start from instead of the interpolation (e.g. another model's
    band). Returns (images, energies, barrier_fwd, dE)."""
    prod = prod.copy()
    minimize_rotation_and_translation(reac, prod)
    inner = ([g.copy() for g in guess] if guess
             else [reac.copy() for _ in range(n_images)])
    images = [reac.copy()] + inner + [prod]
    for im in images:
        im.calc = own_copy(calc)
    for im in (images[0], images[-1]):  # fixed: compute once, not at every step
        im.calc = SinglePointCalculator(im, energy=im.get_potential_energy(),
                                        forces=im.get_forces())
    neb = BatchedNEB(
        images, climb=False, allow_shared_calculator=True, method="improvedtangent"
    )
    if not guess:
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
    freq: also compute harmonic frequencies (arcskin.vibrations) of every reactant
    and product molecule and of the highest image. A molecule with an
    imaginary mode (|nu| > freq_threshold cm^-1) isn't a minimum, so the
    pathway is marked not sane; the highest image should have exactly one
    (a transition state), which is reported but doesn't change `sane`. Also gives
    the free energies Ga and dG at `temperature` (K) and 1 bar, relative to the
    separated reactants (see freq_report); Ea and dE stay electronic energies.
    refine_ts: optimise the highest image to the saddle point with Sella
    (vibrations.refine_ts); Ea is then that of the saddle point and Ea_neb the band's."""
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
