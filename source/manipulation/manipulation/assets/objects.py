"""Object asset configurations loaded from local USD files."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg

##
# Paths
##

MANIPULATION_USD_DIR = Path(__file__).resolve().parents[4] / "usd"
"""Directory containing the USD files for this project."""


def usd_path(*parts: str) -> str:
    """Return an absolute path to a USD asset in this project."""
    return str(MANIPULATION_USD_DIR.joinpath(*parts))


##
# Objects
##

TABLE_CFG = AssetBaseCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=usd_path("object", "table.usd"),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
    ),
)
"""Configuration for the table USD asset."""

TOTE_COLLISION_CFG = AssetBaseCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=usd_path("object", "tote_collision.usd"),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
    ),
)
"""Configuration for the tote collision USD asset."""

