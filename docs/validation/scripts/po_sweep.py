"""Physical-Optics monostatic sigma(phi) (theta = 90 deg) of the solved mesh: polarization-independent co-pol
estimate (no edge diffraction, no multiple bounce). Usage: python po_sweep.py result.h5 out.npz [step_deg]"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import vlib as V
d = V.load_result(sys.argv[1]); step = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
phis = np.arange(0, 180 + 1e-9, step)
out = {}
for fr in (10e9, 12.5e9, 15e9):
    k = 2 * np.pi * fr / V.C0
    s = []
    for ph in phis:
        F, _ = V.po_far_field_mono(d["v"], d["t"], k, 90.0, ph, "theta")
        s.append(4 * np.pi * abs(F[0]) ** 2)
    out[f"f{fr/1e9:g}"] = np.array(s)
    print(fr, flush=True)
np.savez(sys.argv[2], phi=phis, **out)
