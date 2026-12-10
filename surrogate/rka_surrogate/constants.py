"""Physical constants identical to core/common/include/rka/types.hpp (rka::phys)."""
import math

C0 = 299792458.0              # m/s
MU0 = 1.25663706212e-6        # H/m  (CODATA 2018, as in the C++ core)
ETA0 = MU0 * C0               # ohm
PI = math.pi


def wavenumber(frequency_hz):
    return 2.0 * PI * frequency_hz / C0
