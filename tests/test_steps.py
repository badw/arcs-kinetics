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


def test_plot(tmp_path):
    """arcskin plot writes the profile, network map and barrier chart."""
    db = TinyDB(tmp_path / "db.json")
    cli.save(db, "NO2.NO2", status="complete", model="aimnet2nse", neb=[{
        "pathway": 0, "reactants": ["[O]N=O"] * 2, "products": ["[N]=O"] * 2 + ["O=O"],
        "Ea": 1.683, "dE": 1.606, "sane": True, "kind": "barrier"}])
    rev = [s for s in cli.all_steps(db, 1.0, model="aimnet2nse", reverse=True)
           if s["direction"] == "reverse"][0]
    db.table("networks").insert({"overall": "[N]=O + [N]=O + O=O -> [O]N=O + [O]N=O",
                                 "status": "found", "mechanism": [dict(rev, times=1)]})
    db.close()
    cli.main(["--db", str(tmp_path / "db.json"), "plot", "2 [N]=O + O=O -> 2 [O]N=O",
              "--dir", str(tmp_path)])
    for kind in ("profile", "routes", "network", "barriers"):
        assert (tmp_path / f"2N_O+O_O_to_2O_N_O_{kind}.png").stat().st_size > 0
