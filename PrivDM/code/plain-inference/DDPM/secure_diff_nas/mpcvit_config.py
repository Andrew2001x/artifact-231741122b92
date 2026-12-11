"""Names and penalty settings for the offline-cost MPCViT search."""
from pathlib import Path


ARCHIVED_RUN = "mpcvit_v1"
TWO_SEED_RUN = "mpcvit_offline_v1"
RUN_NAME = "mpcvit_offline_4seeds_v1"
SEEDS = (52901, 52902, 52903, 52904)
VARIANT_PREFIX = "MPCViT-offline4-"
VARIANT_RUNS = {"MPCViT": ARCHIVED_RUN, "MPCViT-offline": TWO_SEED_RUN, VARIANT_PREFIX[:-1]: RUN_NAME}
MPCVIT_RUNS = tuple(VARIANT_RUNS.values())
OUT = Path("results") / RUN_NAME
ARCHIVE = Path("results") / ARCHIVED_RUN
TIME_WEIGHT = 0.15
KEY_WEIGHT = 0.15
SESSION = "fdm-mpcvit-offline-4seeds"
TAG = "mpcvit-offline-4seeds-v1"
