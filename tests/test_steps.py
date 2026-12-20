import pytest
from tinydb import TinyDB

from arcskin import cli


@pytest.mark.parametrize("Ga, Ga_rev", [(1.1, 0.4), (None, None)])
def test_reverse_step_free_energies(tmp_path, Ga, Ga_rev):
    db = TinyDB(tmp_path / "db.json")
    cli.save(db, "NO2.NO2", status="complete", model="m", neb=[{
        "pathway": 0, "reactants": ["[O]N=O"] * 2, "products": ["[N]=O"] * 2 + ["O=O"],
        "Ea": 1.2, "dE": 1.1, "Ga": Ga, "dG": 0.7, "sane": True, "kind": "barrier"}])
    _, rev = sorted(cli.all_steps(db, 5.0, reverse=True), key=lambda s: s["direction"])
    assert rev["direction"] == "reverse"
    assert rev["dG"] == -0.7 and rev["Ga"] == (Ga_rev and pytest.approx(Ga_rev))
