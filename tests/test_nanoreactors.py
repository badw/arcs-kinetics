import os
from types import SimpleNamespace

import pytest

from arcskin import cli


def test_nanoreactors_overlap_and_clean_up(tmp_path, monkeypatch):
    """All MD starts before any is collected; a bad pair doesn't stop the rest."""
    events = []

    def start(args, smiles, directory):
        if "bad" in smiles:
            raise ValueError("bad SMILES")
        os.makedirs(os.path.join(directory, "seed_0"))
        events.append("start")
        return SimpleNamespace(location=directory, stop=lambda: events.append("stop"))

    monkeypatch.setattr(cli, "start_nanoreactor", start)
    pairs = {k: (k, b, str(tmp_path / k)) for k, b in (("a", "O"), ("b", "bad"), ("c", "O"))}
    with pytest.raises(KeyboardInterrupt):
        with cli.nanoreactors(None, pairs) as md:
            assert events == ["start", "start"] and set(md) == {"a", "c"}
            md.pop("a")
            raise KeyboardInterrupt
    assert events[2:] == ["stop"]
    assert (tmp_path / "a" / "seed_0").exists()  # in use: left to its own run
    assert not (tmp_path / "c" / "seed_0").exists()
