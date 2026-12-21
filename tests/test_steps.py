import pytest
from tinydb import TinyDB

from arcskin import cli


def test_reverse_step_is_usable(tmp_path):
    """2 NO2 -> 2 NO + O2 is above --max-ea, but its reverse (Ea - dE) isn't."""
    db = TinyDB(tmp_path / "db.json")
    cli.save(db, "NO2.NO2", status="complete", model="m", neb=[{
        "pathway": 0, "reactants": ["[O]N=O"] * 2, "products": ["[N]=O"] * 2 + ["O=O"],
        "Ea": 1.683, "dE": 1.606, "sane": True, "kind": "barrier"}])
    fwd, rev = sorted(cli.all_steps(db, 1.0, reverse=True), key=lambda s: s["direction"])
    assert fwd["problem"] == "Ea > 1.0"
    assert rev["problem"] == "" and rev["Ea"] == pytest.approx(0.077)
