import pytest
from monty.json import jsanitize
from ase import units
from ase.build import molecule

from arcskin.calculators import get_calculator, is_open_shell, set_state
from arcskin.vibrations import free_energy
from arcskin.nanoreactor_analysis import AnalyseNanoReactor
from arcskin.neb import make_checked_endpoints, make_endpoints, neb_pathway
from arcskin.refine import refine_record
from arcskin.relaxation import batch_relax, geometry_bonds, relax
from arcskin.spin import unpaired_electrons


def test_set_state():
    atoms = set_state(molecule("NO2"), charge=-1, mult=3)
    assert (atoms.info["charge"], atoms.info["mult"]) == (-1, 3)
    assert atoms.get_initial_charges().sum() == -1
    assert atoms.get_initial_magnetic_moments().sum() == 2


@pytest.mark.parametrize("model, package", [
    ("aimnet2nse", "aimnet"), ("gfn2-xtb", "tblite"), ("skala-1.1/def2-svp", "skala")])
def test_triplet_oxygen(model, package):
    pytest.importorskip(package)
    calc = get_calculator(model)
    assert is_open_shell(calc)
    energy = {}
    for mult in (1, 3):
        atoms = set_state(molecule("O2"), mult=mult)
        atoms.calc = calc
        energy[mult] = atoms.get_potential_energy()
    assert energy[3] < energy[1]


def test_unpaired_electrons():
    assert unpaired_electrons([3, 3, 2, 2]) == 4  # 2 O2 + 2 NO: radicals pair up
    assert unpaired_electrons([2, 2, 2, 1]) == 1


def test_free_energy_of_water():
    """NIST: S(298.15 K, 1 bar) = 188.8 J/mol/K, H(298) - H(0) = 9.9 kJ/mol."""
    nu = [1595, 3657, 3756]
    zpe = 0.5 * sum(nu) * units.invcm
    kJ = units.kJ / units.mol
    assert free_energy(molecule("H2O"), 0.0, nu, 1) == pytest.approx(
        zpe + (9.9 - 298.15 * 0.1888) * kJ, abs=0.005)


def test_refined_transition_state():
    """SO3 + H2O: Sella confirms the NEB's barrier, and both free energies include
    the entropy lost when the two molecules come together."""
    pytest.importorskip("aimnet")
    r, p = ["O=S(=O)=O", "O"], ["O=S(=O)(O)O"]
    reac, prod = make_endpoints(r, p)
    energy = AnalyseNanoReactor(model="aimnet2nse").species_energy
    e_r, e_p = [energy(x) for x in r], [energy(x) for x in p]
    path = {"reactants": r, "products": p, "reactants_energies": e_r,
            "products_energies": e_p, "diff": sum(e_p) - sum(e_r)}
    rec = neb_pathway({"reactants": reac, "products": prod, "overall": path},
                      get_calculator("aimnet2nse"), n_images=7, climb=True, freq=True,
                      refine_ts=True)
    assert rec["freq"]["ts"]["refined"] and rec["freq"]["ts"]["n_imag"] == 1
    assert rec["Ea"] == pytest.approx(rec["Ea_neb"], abs=0.02)
    assert 0.3 < rec["dG"] - path["diff"] < 0.8
    assert 0.3 < rec["Ga"] - rec["Ea_iso"] < 0.8
    # refining with the same model, from the record as stored, reproduces it
    calc = get_calculator("aimnet2nse")
    res = refine_record(jsanitize(rec, strict=False), calc, calc)
    assert res["Ea"] == pytest.approx(res["Ea_screen"], abs=1e-4)
    assert res["Ea"] == pytest.approx(rec["Ea"], abs=1e-3)


def test_custom_calculator():
    assert get_calculator("ase.calculators.emt:EMT").name == "emt"


@pytest.mark.parametrize("model, package", [
    ("aimnet2nse", "aimnet"), ("ase.calculators.emt:EMT", "ase")])
def test_batch_relax(model, package):
    """Same result as one by one, for different molecules and spins at once."""
    pytest.importorskip(package)
    calc = get_calculator(model)
    make = lambda: [set_state(molecule(m), mult=s)  # noqa: E731
                    for m, s in (("H2O", 1), ("O2", 3), ("O2", 1), ("NO2", 2))]
    for a, b in zip(batch_relax(make(), calc), make()):
        bonds = geometry_bonds(b)
        relax(b, calc)
        assert a.get_potential_energy() == pytest.approx(b.get_potential_energy(), abs=1e-4)
        assert geometry_bonds(a) == bonds


def test_checked_endpoints():
    pytest.importorskip("aimnet")
    *_, report = make_checked_endpoints(["O=S(=O)=O", "O"], ["O=S(=O)(O)O"],
                                        lambda atoms: get_calculator("aimnet2nse"),
                                        freeze_reacting="fallback", verbose=False)
    assert report["ok"]
