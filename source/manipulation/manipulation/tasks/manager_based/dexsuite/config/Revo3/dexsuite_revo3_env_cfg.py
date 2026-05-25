# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""DexSuite configuration bound to the local RevoArm + Revo3 right-hand USD.

本文件的作用：
1. 把通用 DexSuite 任务绑定到本地的 RevoArm + Revo3 右手 USD 模型。
2. 覆盖机器人初始位姿、动作空间、接触传感器、奖励项和目标采样范围。
3. 这里同时混用了两套坐标：
   - 世界坐标系：`scene.robot.init_state.pos`、`scene.object.init_state.pos`、`scene.table.init_state.pos`
     都是世界坐标。
   - 机器人 root 坐标系：`commands.object_pose.ranges.*` 是相对机器人 root 的目标范围。
   手改时最容易出错的就是把世界坐标和 robot root 坐标弄反。
"""

import torch

from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.utils import configclass

from manipulation.assets.revo_arm_hand import REVOARM_REVO3_RIGHT_HAND_CFG

from ... import dexsuite_env_cfg as dexsuite
from ... import mdp


# Revo3 USD/URDF 里掌心 link 的名字是 "paml"（疑似 palm 拼写错误，但资产里就是这个名字）。
# BrainCo 奖励会把 palm 也纳入 fingers_to_object / fingers_to_object_delta 的距离塑形。
# 如果你再次观察到掌心/手背悬停，可以把 REVO3_REACH_BODY_NAMES 改回只包含 tips。
REVO3_PALM_BODY_NAME = "paml"

# 五个指尖 link 名字，顺序很重要：
# index 0 是大拇指，后面的接触奖励会假设第 0 个传感器就是 thumb。
REVO3_TIP_BODY_NAMES = [
    "right_thumb_tip_Link",
    "right_index_tip_Link",
    "right_middle_tip_Link",
    "right_ring_tip_Link",
    "right_little_tip_Link",
]

# 每个指尖都挂一个 ContactSensor，只过滤与 Object 的接触。
# 传感器名字由 link 名拼出来，后面会动态 setattr 到 scene 上。
REVO3_CONTACT_SENSOR_NAMES = [f"{body_name}_object_s" for body_name in REVO3_TIP_BODY_NAMES]

# 观测用：包含掌心 + 指尖。这样 policy 能知道掌心姿态和指尖位置。
REVO3_HAND_OBS_BODY_NAMES = [REVO3_PALM_BODY_NAME, *REVO3_TIP_BODY_NAMES]

# 靠近奖励用：from BrainCo，BrainCo 的 reward_hand_body_names 包含 palm + five tips。
# 如果想回到更保守的 Revo3 版本，可以改成 REVO3_TIP_BODY_NAMES，只用指尖做靠近奖励。
REVO3_REACH_BODY_NAMES = REVO3_HAND_OBS_BODY_NAMES

# 接触力阈值：from BrainCo，BrainCo good contact / tracking gate 里使用 threshold=1.0。
# 如果 Revo3 接触传感器量级偏小，启动训练后发现 contact reward 长期为 0，再考虑调低。
REVO3_CONTACT_REWARD_THRESHOLD = 1.0


def _revo3_contact_magnitudes(env) -> torch.Tensor:
    """返回每个环境里五个指尖的接触力模长，形状为 `(num_envs, 5)`。

    ContactSensor 给的是世界坐标系下的三维接触力，这里只取 norm。
    输出列顺序与 `REVO3_TIP_BODY_NAMES` 完全一致：
    thumb, index, middle, ring, little。
    """
    contact_magnitudes = []
    for sensor_name in REVO3_CONTACT_SENSOR_NAMES:
        contact_sensor: ContactSensor = env.scene.sensors[sensor_name]
        contact_force = contact_sensor.data.force_matrix_w.view(env.num_envs, 3)
        contact_magnitudes.append(torch.norm(contact_force, dim=-1))
    return torch.stack(contact_magnitudes, dim=1)


def revo3_any_finger_contact(env, threshold: float) -> torch.Tensor:
    """任意一个指尖接触物体。

    这是最宽松的接触奖励，主要用来鼓励策略从“悬停”过渡到“敢碰”。
    """
    return (_revo3_contact_magnitudes(env) > threshold).any(dim=1).float()


def revo3_thumb_contact(env, threshold: float) -> torch.Tensor:
    """大拇指接触物体。

    灵巧抓取里大拇指通常是对指抓取的关键支撑点，所以单独给奖励。
    """
    return (_revo3_contact_magnitudes(env)[:, 0] > threshold).float()


def revo3_other_finger_contact(env, threshold: float) -> torch.Tensor:
    """除大拇指外，至少一个其他手指接触物体。"""
    return (_revo3_contact_magnitudes(env)[:, 1:] > threshold).any(dim=1).float()


def revo3_good_finger_contact(env, threshold: float) -> torch.Tensor:
    """有效抓取接触：大拇指 + 至少一个其他指尖同时接触。

    这是比 `any_finger_contact` 更强的“对指/夹持”条件。
    position/orientation tracking 也用它做门控：先真的抓上，再奖励移动物体。
    """
    contacts = _revo3_contact_magnitudes(env) > threshold
    thumb_contact = contacts[:, 0]
    other_contact = contacts[:, 1:].any(dim=1)
    return (thumb_contact & other_contact).float()


def revo3_object_lift_height(env, max_height: float, threshold: float) -> torch.Tensor:
    """只在有指尖接触时奖励物体抬升高度。

    这样避免策略通过碰撞、桌面弹跳或其它非抓取方式抬起物体拿奖励。
    """
    return mdp.object_lift_height(env, max_height=max_height) * revo3_any_finger_contact(env, threshold)


def revo3_position_command_error_tanh(
    env,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    align_asset_cfg: SceneEntityCfg,
    threshold: float = REVO3_CONTACT_REWARD_THRESHOLD,
) -> torch.Tensor:
    """目标位置跟踪奖励，但必须先满足有效抓取接触。

    command 是机器人 root 坐标系下的目标物体位置，需要先转到世界坐标系。
    如果 `revo3_good_finger_contact` 为 0，位置跟踪奖励也为 0。
    """
    from isaaclab.assets import RigidObject
    from isaaclab.utils.math import combine_frame_transforms

    asset: RigidObject = env.scene[asset_cfg.name]
    obj: RigidObject = env.scene[align_asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    desired_pos_b = command[:, :3]
    desired_pos_w, _ = combine_frame_transforms(asset.data.root_pos_w, asset.data.root_quat_w, desired_pos_b)
    distance = torch.norm(obj.data.root_pos_w - desired_pos_w, dim=1)
    return (1 - torch.tanh(distance / std)) * revo3_good_finger_contact(env, threshold)


def revo3_orientation_command_error_tanh(
    env,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    align_asset_cfg: SceneEntityCfg,
    threshold: float = REVO3_CONTACT_REWARD_THRESHOLD,
) -> torch.Tensor:
    """目标朝向跟踪奖励，同样由有效抓取接触门控。

    Reorient 任务会用这个奖励；Lift 任务在 base cfg 里会关掉 orientation reward。
    """
    from isaaclab.assets import RigidObject
    from isaaclab.utils.math import quat_error_magnitude, quat_mul

    asset: RigidObject = env.scene[asset_cfg.name]
    obj: RigidObject = env.scene[align_asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    desired_quat_b = command[:, 3:7]
    desired_quat_w = quat_mul(asset.data.root_quat_w, desired_quat_b)
    quat_error = quat_error_magnitude(obj.data.root_quat_w, desired_quat_w)
    return (1 - torch.tanh(quat_error / std)) * revo3_good_finger_contact(env, threshold)


@configclass
class RevoArmRevo3RelJointPosActionCfg:
    """相对关节位置控制。

    每个 action step 给当前关节目标位置加一个增量，而不是直接给绝对角度。
    `scale=0.1` 表示归一化动作乘以 0.1 rad 左右的增量。
    如果动作太猛、接触不稳定，可以调小 scale；如果学得太慢，可以略微调大。
    """

    action = mdp.RelativeJointPositionActionCfg(
        asset_name="robot",
        # arm_joint[1-7] 是 7 自由度机械臂；right_.*_joint 是所有右手可动关节。
        # 这里不需要排除 thumb，因为动作空间允许控制所有右手关节。
        joint_names=["arm_joint[1-7]", "right_.*_joint"],
        scale=0.1,
        # 保持 USD/IsaacLab 解析出的关节顺序，避免 action 维度顺序在不同正则间重排。
        preserve_order=True,
    )


@configclass
class RevoArmRevo3RewardCfg(dexsuite.RewardsCfg):
    """Revo3 专用奖励配置。

    这一版奖励整体按 BrainCo grasp 配置抄过来：
    - Revo3 仍然使用自己的 link 名称和接触传感器函数。
    - reward 项、权重、接触阈值、tracking 门控风格尽量对齐 BrainCo。
    - 所有 from BrainCo 的 reward 项都在上方注释标明。
    """

    # from BrainCo: action_l2，抑制过大的动作幅度。
    action_l2 = RewTerm(func=mdp.action_l2_clamped, weight=-0.005)

    # from BrainCo: action_rate_l2，抑制动作高频变化。
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2_clamped, weight=-0.005)

    # from BrainCo: fingers_to_object，BrainCo 使用 object_ee_distance, std=0.4, weight=1。
    # 在 Revo3 里沿用通用项名称 end_effectors_to_object，并在 __post_init__ 里绑定 REVO3_REACH_BODY_NAMES。
    end_effectors_to_object = RewTerm(
        func=mdp.object_ee_distance,
        weight=1.0,
        params={
            "std": 0.4,
            "asset_cfg": SceneEntityCfg("robot", body_names=REVO3_REACH_BODY_NAMES),
        },
    )

    # from BrainCo: fingers_to_object_delta，BrainCo 使用 object_ee_distance_delta, std=0.4, weight=200。
    # 在 Revo3 里沿用通用项名称 end_effectors_to_object_delta。
    end_effectors_to_object_delta = RewTerm(
        func=mdp.object_ee_distance_delta,
        weight=200.0,
        params={
            "std": 0.4,
            "asset_cfg": SceneEntityCfg("robot", body_names=REVO3_REACH_BODY_NAMES),
        },
    )

    # from BrainCo: any_finger_contact，BrainCo weight=0.7, threshold=1.0。
    # 函数换成 Revo3 版本，以匹配 Revo3 指尖传感器命名。
    any_finger_contact = RewTerm(
        func=revo3_any_finger_contact,
        weight=0.7,
        params={"threshold": REVO3_CONTACT_REWARD_THRESHOLD},
    )

    # BrainCo 没有单独 thumb_contact reward；禁用 Revo3 额外项以对齐 BrainCo。
    thumb_contact = None

    # BrainCo 没有单独 other_finger_contact reward；禁用 Revo3 额外项以对齐 BrainCo。
    other_finger_contact = None

    # from BrainCo: good_finger_contact，BrainCo weight=2.0, threshold=1.0。
    # 逻辑仍然是 thumb + at least one other finger，但传感器读数来自 Revo3。
    good_finger_contact = RewTerm(
        func=revo3_good_finger_contact,
        weight=2.0,
        params={"threshold": REVO3_CONTACT_REWARD_THRESHOLD},
    )

    # BrainCo grasp reward 没有显式 lift_height 项；禁用 Revo3 额外抬升奖励以对齐 BrainCo。
    lift_height = None

    # from BrainCo: position_tracking，BrainCo weight=2.0, std=0.2，并用 good contact threshold=1.0 门控。
    # 函数换成 Revo3 版本，以复用 Revo3 good contact 判断。
    position_tracking = RewTerm(
        func=revo3_position_command_error_tanh,
        weight=2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "std": 0.2,
            "command_name": "object_pose",
            "align_asset_cfg": SceneEntityCfg("object"),
            "threshold": REVO3_CONTACT_REWARD_THRESHOLD,
        },
    )

    # from BrainCo: orientation_tracking，BrainCo weight=4.0, std=1.5，并用 good contact threshold=1.0 门控。
    # Lift 任务仍会在父类 DexsuiteLiftEnvCfg 里把 orientation_tracking 置为 None。
    orientation_tracking = RewTerm(
        func=revo3_orientation_command_error_tanh,
        weight=4.0,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "std": 1.5,
            "command_name": "object_pose",
            "align_asset_cfg": SceneEntityCfg("object"),
            "threshold": REVO3_CONTACT_REWARD_THRESHOLD,
        },
    )

    # from BrainCo: success，BrainCo weight=10, pos_std=0.1, rot_std=0.5。
    # Lift 任务仍会在父类 DexsuiteLiftEnvCfg 里把 rot_std 置为 None。
    success = RewTerm(
        func=mdp.success_reward,
        weight=10,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "pos_std": 0.1,
            "rot_std": 0.5,
            "command_name": "object_pose",
            "align_asset_cfg": SceneEntityCfg("object"),
        },
    )

    # from BrainCo: early_termination，BrainCo 只惩罚 abnormal_robot，weight=-1。
    early_termination = RewTerm(
        func=mdp.is_terminated_term,
        weight=-1,
        params={"term_keys": "abnormal_robot"},
    )


@configclass
class RevoArmRevo3MixinCfg:
    """把通用 DexSuite env 改造成 RevoArm + Revo3 env。

    这个 mixin 会同时作用于 Reorient/Lift 以及 Play 版本。
    也就是说下面改的机器人姿态、物体位置、接触传感器，对四个环境类都生效。
    """

    rewards: RevoArmRevo3RewardCfg = RevoArmRevo3RewardCfg()
    actions: RevoArmRevo3RelJointPosActionCfg = RevoArmRevo3RelJointPosActionCfg()

    def __post_init__(self: dexsuite.DexsuiteReorientEnvCfg):
        super().__post_init__()

        # ----------------------------- 机器人初始位姿 -----------------------------
        # pos 是世界坐标系下机器人 root 的位置。
        # 当前桌面上表面 z = table_center_z(0.38) + table_thickness(0.04)/2 = 0.40。
        # 如果 USD 的 robot root 在基座底部，z=0.40 表示基座贴在桌面上；
        # 如果 root 在基座中心，则需要把 z 调高一个基座半高。
        self.scene.robot = REVOARM_REVO3_RIGHT_HAND_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot",
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.84, 0.0, 0.40),
                # 四元数格式是 (w, x, y, z)。
                # (0, 0, 0, 1) 表示绕世界 Z 轴 yaw 180 度，用来让手/臂正面朝桌子。
                # 如果发现机器人又背对桌子，优先检查这里，而不是盲目改 command pos_x。
                rot=(0.0, 0.0, 0.0, 1.0),
                joint_pos={
                    # 机械臂初始姿态。arm_joint4=1.2 让手臂预先抬起/伸出一点。
                    # 如果手离桌面太高/太低，通常先调 robot pos.z 和 arm_joint4。
                    "arm_joint1": 0.0,
                    "arm_joint2": 0.0,
                    "arm_joint3": 0.0,
                    "arm_joint4": 1.2,
                    "arm_joint5": 0.0,
                    "arm_joint6": 0.0,
                    "arm_joint7": 0.0,
                    # 不能写 "right_.*_joint": 0.0 后再显式写 thumb 关节。
                    # IsaacLab 会认为同一个关节被多个 pattern 匹配并报 Multiple matches。
                    # 这里用负向前瞻排除 thumb：非大拇指右手关节统一置 0。
                    "right_(?!thumb).*_joint": 0.0,
                    # 大拇指初始姿态。Revo3 大拇指有些关节正方向/负方向不符合直觉。
                    # 如果看到“大拇指反驱”或一开始姿态别扭，可以从这几项开始微调。
                    "right_thumb_CMP_joint": -0.45,
                    "right_thumb_CMR_joint": 0.35,
                    "right_thumb_MCP_joint": 0.15,
                    "right_thumb_PIP_joint": 0.0,
                    "right_thumb_DIP_joint": 0.0,
                },
                joint_vel={".*": 0.0},
            ),
        )

        # reset 时固定机械臂 1-6 轴和全部手指关节到 init_state 附近，不额外随机扰动。
        # 这能减少初期训练难度。训练稳定后可把 position_range 放宽一点做鲁棒性。
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=["arm_joint[1-6]", "right_.*_joint"]),
                "position_range": [0.0, 0.0],
                "velocity_range": [0.0, 0.0],
            },
        )

        # arm_joint7 单独 reset。第 7 轴通常影响末端朝向，若要随机腕部旋转，可优先改这里。
        self.events.reset_robot_terminal_joint = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names="arm_joint7"),
                "position_range": [0.0, 0.0],
                "velocity_range": [0.0, 0.0],
            },
        )

        # ----------------------------- 场景摆放与目标采样 -----------------------------
        # object/table 的 init_state.pos 是世界坐标。
        # table 是一个 cuboid，size 在 dexsuite_env_cfg.py 里是 (0.8, 1.5, 0.04)。
        # 当前 table center=(0.42,0,0.38)，桌面上平面 z=0.40，x 范围约 [0.02,0.82]。
        self.scene.object.init_state.pos = (0.42, 0.0, 0.42)
        self.scene.table.init_state.pos = (0.42, 0.0, 0.38)

        # command range 是机器人 root 坐标系，不是世界坐标。
        # 因为 robot root yaw 翻转 180 度，世界中桌子在 robot 的 +X 方向。
        # 如果你改 robot rot 或 robot pos，一定要重新检查这里是否还在桌子/物体前方。
        self.commands.object_pose.ranges.pos_x = (0.20, 0.30)
        self.commands.object_pose.ranges.pos_y = (-0.15, 0.15)
        self.commands.object_pose.ranges.pos_z = (0.20, 0.45)

        # 关闭物体点云红点可视化。红点只是 observation point cloud，不是接触点。
        # 调试 perception 时可以改回 True，但训练时关掉更清爽，也少一些渲染干扰。
        self.observations.perception.object_point_cloud.params["visualize"] = False

        # ----------------------------- 指尖接触传感器 -----------------------------
        # 为每个指尖 link 创建一个只看 Object 的接触传感器。
        # 传感器读数用于上面的 any/thumb/other/good contact 奖励和 proprio contact_state。
        for body_name, sensor_name in zip(REVO3_TIP_BODY_NAMES, REVO3_CONTACT_SENSOR_NAMES, strict=True):
            setattr(
                self.scene,
                sensor_name,
                ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + body_name,
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                ),
            )

        # 接触力观测，输出为机器人基座坐标系下的五个指尖接触力。
        # clip 防止极端接触力把 observation normalization 冲坏。
        self.observations.proprio.contact_state = ObsTerm(
            func=mdp.contact_forces_b,
            params={"contact_sensor_names": REVO3_CONTACT_SENSOR_NAMES},
            clip=(-20.0, 20.0),
        )

        # 末端状态观测仍然包含 palm + tips，给 policy 更多姿态信息。
        self.observations.proprio.end_effectors_state_b.params["body_asset_cfg"].body_names = REVO3_HAND_OBS_BODY_NAMES

        # from BrainCo: 靠近奖励绑定 palm + tips；如需更保守的 Revo3 风格，可改 REVO3_REACH_BODY_NAMES。
        self.rewards.end_effectors_to_object.params["asset_cfg"] = SceneEntityCfg(
            "robot",
            body_names=REVO3_REACH_BODY_NAMES,
        )
        self.rewards.end_effectors_to_object_delta.params["asset_cfg"] = SceneEntityCfg(
            "robot",
            body_names=REVO3_REACH_BODY_NAMES,
        )


@configclass
class DexsuiteRevoArmRevo3ReorientEnvCfg(RevoArmRevo3MixinCfg, dexsuite.DexsuiteReorientEnvCfg):
    pass


@configclass
class DexsuiteRevoArmRevo3ReorientEnvCfg_PLAY(RevoArmRevo3MixinCfg, dexsuite.DexsuiteReorientEnvCfg_PLAY):
    pass


@configclass
class DexsuiteRevoArmRevo3LiftEnvCfg(RevoArmRevo3MixinCfg, dexsuite.DexsuiteLiftEnvCfg):
    pass


@configclass
class DexsuiteRevoArmRevo3LiftEnvCfg_PLAY(RevoArmRevo3MixinCfg, dexsuite.DexsuiteLiftEnvCfg_PLAY):
    pass
