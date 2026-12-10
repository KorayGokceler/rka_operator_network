"""Dataset generation for the RCS neural-operator surrogate (morph -> rka_solve -> shards).

``python -m rka_py.datagen plan|run|inspect|merge|base`` - see docs/DATA_GENERATION.md.
"""

from .profiles import PROFILES, Profile, get_profile
from .sampling import plan_designs, read_manifest, write_manifest
from .shard import ShardSet, ShardWriter

__all__ = ["PROFILES", "Profile", "get_profile", "plan_designs", "read_manifest", "write_manifest", "ShardSet",
           "ShardWriter"]
