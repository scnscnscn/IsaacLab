"""Minkowski-backed Go2 skill walk config.

This file keeps the original skill-walk task unchanged and provides a dedicated
entry point for the raycaster -> completion -> sampler pipeline.
"""

from __future__ import annotations

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterColorCfg, patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import NoiseModelWithPeriodicBiasCfg
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from .go2_loco_skill_walk_cfg import (
    ActionsCfg,
    CommandsCfg,
    CurriculumCfg,
    EventCfg,
    Go2LocomotionSkillEnvCfg as BaseGo2LocomotionSkillEnvCfg,
    Go2LocomotionSkillEnvCfg_Play as BaseGo2LocomotionSkillEnvCfg_Play,
    ObservationsCfg as BaseObservationsCfg,
    RewardsCfg,
    TerminationsCfg,
    MySceneCfg as BaseMySceneCfg,
)

import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp


@configclass
class MySceneCfg(BaseMySceneCfg):
    base_map_scanner = RayCasterColorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterColorCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        max_distance=100.0,
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=(1.6, 1.0)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class ObservationsCfg(BaseObservationsCfg):
    @configclass
    class MapScans(BaseObservationsCfg.MapScans):
        height_scan = ObsTerm(
            func=mdp.height_scan_minkowski,
            params={"sensor_cfg": SceneEntityCfg("base_map_scanner"), "offset": 0.0},
            scale=2.0,
            clip=(-1.5, 1.5),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 1

    @configclass
    class MapScansNoised(BaseObservationsCfg.MapScansNoised):
        height_scan_low_freq = ObsTerm(
            func=mdp.height_scan_minkowski,
            params={"sensor_cfg": SceneEntityCfg("base_map_scanner"), "offset": 0.0},
            clip=(-1.5, 1.5),
            scale=2.0,
            noise=NoiseModelWithPeriodicBiasCfg(
                noise_cfg=Unoise(operation="add", n_min=-0.05, n_max=0.05),
                bias_noise_cfg=Unoise(operation="abs", n_min=-0.1, n_max=0.1),
                sample_bias_per_component=False,
                bias_resample_interval=(0.5, 10.0),
                dt=0.02,
            ),
        )

    @configclass
    class MapScansMinkowski(BaseObservationsCfg.MapScans):
        height_scan = ObsTerm(
            func=mdp.height_scan_minkowski,
            params={"sensor_cfg": SceneEntityCfg("base_map_scanner"), "offset": 0.0},
            scale=2.0,
            clip=(-1.5, 1.5),
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 1

    mapScans: MapScans = MapScans()
    mapScansMinkowski: MapScansMinkowski = MapScansMinkowski()

    mapScans_noised: MapScansNoised = MapScansNoised()


@configclass
class Go2LocomotionSkillEnvCfg(BaseGo2LocomotionSkillEnvCfg):
    scene: MySceneCfg = MySceneCfg(num_envs=16, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()


class Go2LocomotionSkillEnvCfg_Play(BaseGo2LocomotionSkillEnvCfg_Play):
    scene: MySceneCfg = MySceneCfg(num_envs=16, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()


class Go2LocomotionSkillEnvCfg_DataCollection(Go2LocomotionSkillEnvCfg):
    pass