"""Problem-size / memory estimation for a mesh at a given frequency.

Memory model (``estimated_memory_bytes``)
-----------------------------------------
* Dense MoM (complex128 impedance matrix): ``16 N^2`` + ``200 N`` (vectors, GMRES basis,
  RWG data) + mesh data (24 B/vertex + 12 B/triangle) + 64 MiB fixed runtime overhead.
* MLFMA: a rough empirical model of **3 kB per unknown** (near-field matrix in single
  precision, translation/aggregation operators, octree, Krylov basis; plausible range
  2-4 kB/unknown, 12 GB budget at N = 1e6 leaves 12 kB/unknown of headroom) + mesh data + 64 MiB.
The number reported is the one for the recommended method; both are also returned as
``estimated_memory_bytes_mom`` / ``estimated_memory_bytes_mlfma``.
"""

from __future__ import annotations

import numpy as np
from scipy import constants

from .topology import mesh_stats

C0: float = float(constants.c)

MOM_MAX_UNKNOWNS = 15000
MLFMA_BYTES_PER_UNKNOWN = 3000
_OVERHEAD = 64 * 1024**2


def edge_length_for(frequency_hz: float, elements_per_wavelength: float = 10) -> float:
    """Mesh edge length [m] giving ``elements_per_wavelength`` edges per wavelength."""
    if frequency_hz <= 0 or elements_per_wavelength <= 0:
        raise ValueError("frequency_hz and elements_per_wavelength must be positive")
    return C0 / float(frequency_hz) / float(elements_per_wavelength)


def estimate(vertices: np.ndarray, triangles: np.ndarray, frequency_hz: float) -> dict:
    """Estimate unknowns, method and memory (see module docstring) for ``frequency_hz``.

    Returns wavelength_m, max_edge_wavelengths, n_unknowns, recommended_method ("mom" if
    N <= 15000 else "mlfma"), estimated_memory_bytes, mesh_ok (max edge <= lambda/8) and
    ``warnings`` (list of Turkish strings).
    """
    if frequency_hz <= 0:
        raise ValueError("frequency_hz must be positive")
    st = mesh_stats(vertices, triangles)
    lam = C0 / float(frequency_hz)
    n = int(st["n_edges"])
    method = "mom" if n <= MOM_MAX_UNKNOWNS else "mlfma"
    mesh_bytes = 24 * st["n_vertices"] + 12 * st["n_triangles"]
    mem_mom = 16 * n * n + 200 * n + mesh_bytes + _OVERHEAD
    mem_mlfma = MLFMA_BYTES_PER_UNKNOWN * n + mesh_bytes + _OVERHEAD
    max_edge_wl = st["max_edge_m"] / lam
    mesh_ok = bool(st["max_edge_m"] <= lam / 8.0)

    warnings: list[str] = []
    if st["n_triangles"] == 0:
        warnings.append("Ağda üçgen yok.")
    if not mesh_ok:
        warnings.append(
            f"Ağ bu frekans için çok kaba: en uzun kenar λ/{1.0 / max_edge_wl:.1f} "
            f"(λ/8 veya daha ince olmalı); doğruluk düşebilir."
        )
    elif st["max_edge_m"] < lam / 40.0 and n > 0:
        warnings.append(
            "Ağ gereğinden çok ince (en uzun kenar < λ/40); bilinmeyen sayısı gereksiz yüksek olabilir."
        )
    if not st["closed"]:
        warnings.append("Yüzey kapalı değil; MFIE/CFIE kullanılamaz, EFIE kullanılacaktır.")
    if st["non_manifold_edges"] > 0:
        warnings.append(
            f"Ağda {st['non_manifold_edges']} çok yüzlü (non-manifold) kenar var; bu kenarlar "
            "RWG bilinmeyeni oluşturmaz."
        )
    if n > 1_000_000:
        warnings.append(
            f"Bilinmeyen sayısı ({n:,}) 1 milyonu aşıyor; bellek ve süre hedefleri aşılabilir."
        )
    if method == "mom" and mem_mom > 8 * 1024**3:
        warnings.append("Yoğun MoM matrisi 8 GB'ı aşıyor; MLFMA tercih edin.")
    return {
        "wavelength_m": lam,
        "max_edge_wavelengths": max_edge_wl,
        "n_unknowns": n,
        "recommended_method": method,
        "estimated_memory_bytes": int(mem_mom if method == "mom" else mem_mlfma),
        "estimated_memory_bytes_mom": int(mem_mom),
        "estimated_memory_bytes_mlfma": int(mem_mlfma),
        "mesh_ok": mesh_ok,
        "warnings": warnings,
    }
