"""Shared helpers for Revo and Tianji asset configurations."""

from copy import deepcopy

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from .objects import usd_path

##
# Actuator settings
##

ARM_ACTUATOR = ImplicitActuatorCfg(
    joint_names_expr=["arm_joint[1-7]"],
    effort_limit_sim=108.0,
    velocity_limit_sim=3.2,
    stiffness=400.0,
    damping=80.0,
)
"""Default implicit actuator configuration for arm joints."""

HAND_ACTUATOR = ImplicitActuatorCfg(
    joint_names_expr=[
        ".*thumb.*joint",
        ".*index.*joint",
        ".*middle.*joint",
        ".*ring.*joint",
        ".*little.*joint",
    ],
    effort_limit_sim=10.0,
    velocity_limit_sim=10.0,
    stiffness=20.0,
    damping=1.0,
)
"""Default implicit actuator configuration for hand joints."""

ALL_JOINTS_ACTUATOR = ImplicitActuatorCfg(
    joint_names_expr=[".*"],
    stiffness=100.0,
    damping=10.0,
)
"""Fallback implicit actuator configuration for all joints."""


def usd_spawn_cfg(usd_rel_path: str, *, fix_root_link: bool = True) -> sim_utils.UsdFileCfg:
    """Create a common USD spawn config for local robot assets."""
    return sim_utils.UsdFileCfg(
        usd_path=usd_path(*usd_rel_path.split("/")),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            fix_root_link=fix_root_link,
        ),
    )


def articulation_cfg(
    usd_rel_path: str,
    actuators: dict[str, ImplicitActuatorCfg],
    *,
    fix_root_link: bool = True,
) -> ArticulationCfg:
    """Create a common articulation config for local robot USD assets."""
    return ArticulationCfg(
        spawn=usd_spawn_cfg(usd_rel_path, fix_root_link=fix_root_link),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        actuators={name: deepcopy(cfg) for name, cfg in actuators.items()},
    )
