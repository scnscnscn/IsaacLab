cd /workspace/IsaacLab

unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy

source /workspace/isaacsim/setup_conda_env.sh

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-Skill-Walk-Unitree-Go2-v0-Play \
  --num_envs 3 \
  --checkpoint /workspace/IsaacLab/Go2-Loco-Skill-Walk/2026-02-06_01-46-15/model_5000.pt \
  --agent rsl_rl_distillation_cfg_entry_point
  
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Velocity-Skill-Walk-Minkowski-Unitree-Go2-v0-Play \
  --num_envs 3 \
  --checkpoint /workspace/IsaacLab/Go2-Loco-Skill-Walk/2026-02-06_01-46-15/model_5000.pt \
  --agent rsl_rl_minkowski_cfg_entry_point

docker ps
docker commit <container_id> allinone:v1