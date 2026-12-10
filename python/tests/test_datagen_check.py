"""rka_py.datagen.check on a synthetic shard."""
import numpy as np

from rka_py.datagen.check import check
from rka_py.datagen.shard import ShardWriter
from test_datagen import fake_record, tiny_profile


def test_check_reports_and_plots(tmp_path):
    prof = tiny_profile()
    p = tmp_path / "s.h5"
    with ShardWriter(p, prof) as w:
        w.write_design(fake_record(prof, "d000000", seed=1))
        w.write_design(fake_record(prof, "d000001", seed=2))
    s = check([str(p)], out=str(tmp_path / "plots"), threads=20, n_manifest=240)
    assert s["designs"] == 2 and s["problems"] == []
    r = s["rows"][0]
    assert r["it_mean"] == 12 and r["n_exc"] == prof.n_phi * prof.n_pol and r["bad_labels"] == 0
    assert s["core_h_per_design_frequency"] > 0 and s["extrapolated_total_core_h"] > 0
    assert len(s["plots"]) == prof.n_freq
