"""Dataset generation for the RCS neural-operator surrogate (morph -> rka_solve -> shards).

``python -m rka_py.datagen plan|run|inspect|merge|base`` - see docs/DATA_GENERATION.md.
"""

import os as _os

# cores of this process, read before gmsh can be imported (see DesignRunner._execute)
CPUS = _os.sched_getaffinity(0) if hasattr(_os, "sched_getaffinity") else None

from .profiles import PROFILES, Profile, get_profile  # noqa: E402
from .sampling import plan_designs, read_manifest, write_manifest  # noqa: E402
from .shard import ShardSet, ShardWriter  # noqa: E402

__all__ = ["PROFILES", "Profile", "get_profile", "plan_designs", "read_manifest", "write_manifest", "ShardSet",
           "ShardWriter"]
