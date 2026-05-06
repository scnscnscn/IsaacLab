conda activate env_isaaclab50

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-Skill-Walk-Unitree-Go2-v0-Play \
  --num_envs 6 \
  --checkpoint /home/nerv/桌面/IsaacLab2.2-pre_terrain_image/Go2-Loco-Skill-Walk/2026-02-06_01-46-15/model_5000.pt \
  --agent rsl_rl_distillation_cfg_entry_point