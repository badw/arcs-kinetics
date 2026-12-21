"""
Every energy/force calculator used by arcskin, chosen by model name:

    aimnet2nse (default), aimnet2, ...   AIMNet2 neural network potentials
    gfn2-xtb, gfn1-xtb                   xTB (tblite)
    skala-1.1, skala-1.1/def2-svp        Skala DFT functional (PySCF), optional /basis
    pyscf:b3lyp-d3bj/def2-svp, ...       standard DFT functional (PySCF), optional
                                         -d3bj / -d3zero dispersion and /basis
    module:function                      any other ASE calculator: what that function
                                         (or class) returns when called, e.g.
                                         mace.calculators:mace_off

    from arcskin.calculators import get_calculator, set_state
    atoms.calc = get_calculator("skala-1.1/def2-svp")
    set_state(atoms, charge=0, mult=2)

One calculator is shared by many species, so each Atoms carries its own charge
and multiplicity: always use ``set_state``. The closed-shell ``aimnet2`` ignores
the spin and badly overbinds radicals (it puts N2O4 ~4.4 eV below 2 NO2; the
experimental value is ~0.6 eV, which aimnet2nse reproduces).

Set ARCSKIN_MODEL to change the default model.
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import re
import warnings
from pkgutil import resolve_name

import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.mixing import SumCalculator

# AIMNet2 loads its TorchScript models with torch.jit.load (deprecated in newer torch)
warnings.filterwarnings("ignore", message=r"`torch.jit.load` is deprecated",
                        category=FutureWarning)

DEFAULT_MODEL = os.environ.get("ARCSKIN_MODEL", "aimnet2nse")
SKALA_BASIS = "def2-tzvp"

_calcs = {}


def _aimnet(model):
    import warp as wp

    wp.config.log_level = wp.LOG_WARNING  # no 'Warp initialized' banner
    from aimnet.calculators import AIMNet2ASE

    return AIMNet2ASE(model)


def _xtb(model):
    from tblite.ase import TBLite

    # without spin polarisation GFN2 puts singlet O2 below the triplet
    return TBLite(method={"gfn1-xtb": "GFN1-xTB", "gfn2-xtb": "GFN2-xTB"}[model],
                  spin_polarization=1.0, max_iterations=1000, verbosity=0)


def _skala(model, **kw):
    """Skala's ASE calculator (PySCF, density fitting), for xc[/basis]."""
    import torch

    torch.serialization.add_safe_globals([slice])  # e3nn < 0.5.5 with torch >= 2.6
    for name in ("httpx", "httpx2", "huggingface_hub"):  # model download/check requests
        logging.getLogger(name).setLevel(logging.WARNING)
    from skala.ase import Skala

    xc, _, basis = model.partition("/")
    return Skala(xc=xc, basis=basis or SKALA_BASIS, with_density_fit=True,
                 auxbasis="def2-universal-jkfit", **kw)


def _pyscf(model):
    """pyscf:xc[-d3bj|-d3zero][/basis]: a standard functional, which Skala's
    calculator hands to PySCF, plus D3 dispersion from simple-dftd3 (Skala's own
    D3 is only for its functionals)."""
    xc, _, basis = model.removeprefix("pyscf:").partition("/")
    xc, disp = re.fullmatch(r"(.+?)(?:-(d3bj|d3zero))?", xc).groups()
    # Skala has its own (slower, torch) versions of these; "x,c" makes PySCF's run
    native = f"{xc},{xc}" if xc in ("pbe", "tpss", "scan", "rscan", "r2scan") else xc
    dft = _skala(f"{native}/{basis}", with_dftd3=False)
    if not disp:
        return dft
    from dftd3.ase import DFTD3

    return SumCalculator([dft, DFTD3(method=xc, damping=disp)])


def is_dft(model):
    return model.startswith(("skala", "pyscf:"))


def cheap_model(model):
    """Model for many quick relaxations (MD frames, spin states)."""
    return "aimnet2nse" if is_dft(model) else model


def get_calculator(model=None, threads=None):
    """The ASE calculator for a model name, one per process. `threads`: limit
    the CPU threads of this process (for worker processes)."""
    if threads:
        import torch

        torch.set_num_threads(threads)
    model = model or DEFAULT_MODEL
    if threads and is_dft(model):  # PySCF's OpenMP threads too
        from pyscf import lib

        with warnings.catch_warnings():  # pip's macOS PySCF has no OpenMP: 1 core
            warnings.simplefilter("ignore")
            lib.num_threads(threads)
    if model not in _calcs:
        if model.startswith("pyscf:"):
            _calcs[model] = _pyscf(model)
        elif ":" in model:
            _calcs[model] = resolve_name(model)()
        else:
            build = (_skala if is_dft(model) else
                     _xtb if model.endswith("-xtb") else _aimnet)
            _calcs[model] = build(model)
    return _calcs[model]


def is_open_shell(calc):
    """Does the energy depend on the multiplicity?"""
    return getattr(getattr(calc, "base_calc", None), "is_nse",
                   "multiplicity" in getattr(calc, "parameters", {}))


def model_name(calc):
    """Model name of a calculator (its repr if not from get_calculator)."""
    return next((name for name, c in _calcs.items() if c is calc), repr(calc))


def lowest_mult(atoms, charge=0):
    """Lowest multiplicity allowed by the electron count."""
    return (int(atoms.numbers.sum()) - int(charge)) % 2 + 1


def set_state(atoms, charge=0, mult=None):
    """Store charge and multiplicity where the calculators read them: atoms.info
    (AIMNet2) and the initial charges / magnetic moments (tblite, Skala), of
    which only the sums matter."""
    if mult is None:
        mult = lowest_mult(atoms, charge)
    atoms.info["charge"] = int(charge)
    atoms.info["mult"] = int(mult)
    first = np.eye(1, len(atoms))[0]
    atoms.set_initial_charges(int(charge) * first)
    atoms.set_initial_magnetic_moments((int(mult) - 1) * first)
    return atoms


def own_copy(calc):
    """A separate xTB/DFT calculator with the same settings, e.g. for each NEB
    image: ASE then caches its results and the SCF restarts from that image's
    density. Other calculators are returned as they are, to be shared."""
    if isinstance(calc, SpinEnvelope):
        return SpinEnvelope(calc.base, calc.mults)
    if isinstance(calc, SumCalculator):
        return SumCalculator([own_copy(c) for c in calc.mixer.calcs])
    if "multiplicity" in getattr(calc, "parameters", {}):
        return type(calc)(**calc.parameters)
    return calc


class SpinEnvelope(Calculator):
    """ASE calculator giving, at each geometry, the lowest-energy of several
    spin states (energy and forces of that state; `mult` says which).

    The low-spin state is closed-shell in every model here, so it can't describe
    a bond breaking into two radicals: for N2O5 -> NO2 + NO3 the aimnet2nse
    singlet climbs to ~4.9 eV as the fragments separate, while the triplet
    levels off at ~1.4 eV
    (isolated fragments: 1.2 eV). The open-shell singlet the real system
    follows is close to min(singlet, triplet), so NEB on this envelope gives a
    sensible bond-fission / radical-recombination profile. Costs one
    evaluation per state."""

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, base, mults):
        super().__init__()
        self.base, self.mults, self.mult = base, list(mults), None
        self.calcs = [own_copy(base) for _ in self.mults]

    def calculate(self, atoms=None, properties=("energy",),
                  system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        charge = int(self.atoms.info.get("charge", 0))
        runs = []
        for m, calc in zip(self.mults, self.calcs):  # each caches its own results
            a = set_state(self.atoms.copy(), charge, m)
            a.calc = calc
            runs.append((float(a.get_potential_energy()), m, a))
        e, self.mult, a = min(runs, key=lambda r: r[0])
        self.results = {"energy": e, "free_energy": e}
        if "forces" in properties:  # only the lower state's (a DFT gradient is costly)
            self.results["forces"] = a.get_forces().copy()


def batch_eval(calc, positions, numbers, charge, mults):
    """AIMNet2 energies (B,) and forces (B, N, 3) of B structures with the same
    atoms, in ONE model call (each with its own multiplicity). The per-call
    overhead (~6 ms) dominates for small molecules, so a NEB band of 13 images
    costs about as much as one image this way."""
    import torch

    base = calc.base_calc
    dev = base.device
    B = len(positions)
    data = {
        "coord": torch.tensor(np.asarray(positions), dtype=torch.float32, device=dev),
        "numbers": torch.tensor(np.tile(np.asarray(numbers), (B, 1)), dtype=torch.int64,
                                device=dev),
        "charge": torch.full((B,), float(charge), dtype=torch.float32, device=dev),
        "mult": torch.tensor(np.asarray(mults, float), dtype=torch.float32, device=dev),
    }
    res = base(data, forces=True, stress=False,
               validate_species=getattr(calc, "validate_species", True))
    e = res["energy"].detach().cpu().numpy().reshape(B).astype(float)
    f = res["forces"].detach().cpu().numpy().reshape(B, -1, 3).astype(float)
    return e, f


def can_batch(calc):
    return hasattr(calc, "base_calc") and hasattr(calc.base_calc, "device")


class BandCalculator(Calculator):
    """Batched AIMNet2 calculator for NEB bands (and other sets of structures).

    prefetch(list_of_atoms) evaluates every structure not yet seen in one
    model call, at each multiplicity in `mults`, keeping the lowest (one mult
    = a fixed spin state; two = the spin envelope of SpinEnvelope, plain min;
    None = each structure's own, from atoms.info).
    Ordinary ASE calls are then served from that cache (or evaluated on the
    spot, still batched over the mults). `mult` is the state of the last
    structure returned. Structures carry their charge in atoms.info."""

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, base, mults=None, max_cache=2000):
        super().__init__()
        self.base, self.mults, self.mult = base, mults and list(mults), None
        self._cache, self.max_cache = {}, max_cache

    def _mults(self, atoms):
        return self.mults or [int(atoms.info.get("mult", 1))]

    def _key(self, atoms):
        return (atoms.numbers.tobytes(), atoms.positions.tobytes(),
                int(atoms.info.get("charge", 0)), *self._mults(atoms))

    def prefetch(self, images):
        todo, seen = [], set()
        for a in images:
            k = self._key(a)
            if k not in self._cache and k not in seen:
                seen.add(k)
                todo.append(a)
        if not todo:
            return
        if len(self._cache) + len(todo) > self.max_cache:
            self._cache.clear()
        groups = {}
        for a in todo:  # one call per composition / charge
            groups.setdefault((a.numbers.tobytes(), int(a.info.get("charge", 0))),
                              []).append(a)
        nm = len(self.mults or [None])
        for (_, charge), grp in groups.items():
            pos = [a.positions for a in grp for _ in range(nm)]
            ms = [m for a in grp for m in self._mults(a)]
            e, f = batch_eval(self.base, pos, grp[0].numbers, charge, ms)
            for i, a in enumerate(grp):
                j = i * nm + int(np.argmin(e[i * nm:(i + 1) * nm]))
                self._cache[self._key(a)] = (float(e[j]), f[j], ms[j])

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        k = self._key(self.atoms)
        if k not in self._cache:
            self.prefetch([self.atoms])
        e, f, self.mult = self._cache[k]
        self.results = {"energy": e, "free_energy": e, "forces": f.copy()}


class ParallelBand(BandCalculator):
    """Band calculator for slow (DFT) models: prefetch evaluates the structures
    at once, one worker process each, with `threads` threads each (default: an
    even share of the CPUs). Each worker keeps its own calculator, so with the
    images in a fixed order each image's SCF restarts from its own last density.
    Same cache and spin handling as BandCalculator; close() stops the workers."""

    def __init__(self, model, mults=None, n=1, threads=None):
        super().__init__(None, mults)
        threads = threads or max(1, (os.cpu_count() or 1) // n)
        ctx = mp.get_context("spawn")
        self._pipes = []
        for _ in range(n):
            mine, theirs = ctx.Pipe()
            ctx.Process(target=_band_worker, args=(theirs, model, threads),
                        daemon=True).start()
            self._pipes.append(mine)

    def prefetch(self, images):
        todo = list({self._key(a): a for a in images
                     if self._key(a) not in self._cache}.values())
        if len(self._cache) + len(todo) > self.max_cache:
            self._cache.clear()
        n = len(self._pipes)
        for i in range(0, len(todo), n):
            chunk = list(zip(self._pipes, todo[i:i + n]))
            for pipe, a in chunk:
                pipe.send((a.numbers, a.positions, int(a.info.get("charge", 0)),
                           self._mults(a)))
            for pipe, a in chunk:
                res = pipe.recv()
                if isinstance(res, Exception):
                    raise res
                self._cache[self._key(a)] = res

    def close(self):
        for pipe in self._pipes:
            pipe.send(None)


def _band_worker(pipe, model, threads):
    """ParallelBand worker: (numbers, positions, charge, mults) -> (energy,
    forces, mult) of the lowest of the spin states; None stops it."""
    from ase import Atoms

    calc, calcs = get_calculator(model, threads), {}
    while (job := pipe.recv()) is not None:
        numbers, positions, charge, mults = job
        try:
            runs = []
            for m in mults:  # one calculator per state, each keeping its SCF
                a = set_state(Atoms(numbers, positions), charge, m)
                a.calc = calcs.setdefault(m, own_copy(calc))
                runs.append((float(a.get_potential_energy()), m, a))
            e, m, a = min(runs, key=lambda r: r[0])
            pipe.send((e, a.get_forces().copy(), m))
        except Exception as err:  # raised again in the main process
            pipe.send(err)
