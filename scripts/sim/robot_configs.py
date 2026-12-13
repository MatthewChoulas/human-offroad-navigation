"""Isaac Lab ArticulationCfg definitions for Clearpath Jackal, Clearpath Husky, and Ghost Robotics Vision 60."""
from pathlib import Path
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "assets" / "robots"

ROBOT_SPECS = {
    "jackal": {
        "kind": "skid_steer",
        "wheel_radius": 0.098,
        "track_width": 0.3756,
        "max_v": 2.0,
        "max_omega": 2.5,
        "spawn_z": 0.16,
        "urdf": ASSETS_DIR / "jackal" / "jackal.urdf",
    },
    "husky": {
        "kind": "skid_steer",
        "wheel_radius": 0.1651,
        "track_width": 0.555,
        "max_v": 1.0,
        "max_omega": 1.5,
        "spawn_z": 0.22,
        "urdf": ASSETS_DIR / "husky" / "husky.urdf",
    },
    "vision60": {
        "kind": "quadruped",
        "max_v": 2.0,
        "max_omega": 1.8,
        "spawn_z": 0.54,
        "urdf": ASSETS_DIR / "vision60" / "vision60_12dof.urdf",
    },
}


def get_robot_cfg(robot_name: str, prim_path: str = "{ENV_REGEX_NS}/Robot") -> ArticulationCfg:
    """Return an Isaac Lab ArticulationCfg for 'jackal', 'husky', or 'vision60'."""
    if robot_name not in ROBOT_SPECS:
        raise ValueError(f"Unknown robot '{robot_name}'. Choose from {list(ROBOT_SPECS)}")
    spec = ROBOT_SPECS[robot_name]
    urdf_path = str(spec["urdf"])

    if spec["kind"] == "skid_steer":
        effort = 40.0 if robot_name == "jackal" else 120.0
        damping = 4.0 if robot_name == "jackal" else 12.0
        return ArticulationCfg(
            prim_path=prim_path,
            spawn=sim_utils.UrdfFileCfg(
                asset_path=urdf_path,
                fix_base=False,
                merge_fixed_joints=True,
                joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                    drive_type="force",
                    target_type="velocity",
                    gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=damping),
                ),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    max_depenetration_velocity=5.0,
                ),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=4,
                    solver_velocity_iteration_count=1,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, spec["spawn_z"]),
                joint_pos={".*_wheel": 0.0},
                joint_vel={".*_wheel": 0.0},
            ),
            actuators={
                "wheels": ImplicitActuatorCfg(
                    joint_names_expr=[".*_wheel"],
                    effort_limit_sim=effort,
                    velocity_limit_sim=25.0,
                    stiffness=0.0,
                    damping=damping,
                ),
            },
        )

    # Ghost Robotics Vision 60 (12-DOF quadruped)
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UrdfFileCfg(
            asset_path=urdf_path,
            fix_base=False,
            merge_fixed_joints=True,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                drive_type="force",
                target_type="position",
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=120.0, damping=6.0),
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=4,
                solver_velocity_iteration_count=1,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, spec["spawn_z"]),
            joint_pos={
                ".*_hip_joint": 0.0,
                ".*_thigh_joint": 0.65,
                ".*_calf_joint": -1.30,
            },
            joint_vel={".*": 0.0},
        ),
        actuators={
            "legs": ImplicitActuatorCfg(
                joint_names_expr=[".*_joint"],
                effort_limit_sim=160.0,
                velocity_limit_sim=18.0,
                stiffness=120.0,
                damping=6.0,
            ),
        },
    )
