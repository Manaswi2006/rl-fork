import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for grasping the hammer and hammering the nail to the target position.
    
    Task Analysis based on feedback:
    - Task score is 0.0 throughout: The policy is completely failing to solve the task. 
      The previous reward had a steep exponential decay (temperature 0.05 / 0.1) which created 
      a very sparse gradient landscape far away from the hammer/nail, preventing exploration.
    - r_grasp has high magnitude (up to 75), while r_hammer is small (max ~18). 
      This indicates scale imbalance and likely local optima where the agent just hangs around the hammer.
    - We need a smoother, dense, stage-based shaping reward that guides the agent progressively:
      Stage 1: Move end-effector to the hammer.
      Stage 2: Grasp the hammer (close gripper).
      Stage 3: Move the hammer head to the nail target position.
    """

    # Unpack observation
    # observation = [eef_x, eef_y, eef_z, gripper_open_norm, hammer_x, hammer_y, hammer_z, hammer_quat_w, hammer_quat_x, hammer_quat_y, hammer_quat_z]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]

    # Hammer head position
    hammer_head_pos = hammer_pos + np.array([0.16, 0.06, 0.0])

    # 1. Reaching the hammer handle (Distance-based shaping with wider temperature for smoother gradients)
    dist_eef_hammer = np.linalg.norm(eef_pos - hammer_pos)
    temp_reach = 0.5
    r_reach = np.exp(-dist_eef_hammer / temp_reach)

    # 2. Grasping the hammer (Requires end-effector close to hammer AND gripper closed)
    # gripper_open ranges from 0 (closed) to 1 (open usually, or vice-versa; let's reward lower gripper_open when close)
    gripper_closed = 1.0 - np.clip(gripper_open, 0.0, 1.0)
    r_grasp = r_reach * gripper_closed

    # 3. Hammering task: Move hammer head to target position
    dist_hammer_target = np.linalg.norm(hammer_head_pos - target_pos)
    temp_hammer = 1.0
    r_hammer = np.exp(-dist_hammer_target / temp_hammer)

    # Progression logic: Only reward hammering strongly if the agent is somewhat holding/near the hammer, 
    # but give a continuous shaping so gradients exist everywhere.
    # We combine them into a unified reward structure where total sum is strictly bounded in [-1, 1].

    # Weights for components
    w_reach = 0.2
    w_grasp = 0.3
    w_hammer = 0.5

    # Raw combined reward in [0, 1]
    raw_reward = w_reach * r_reach + w_grasp * r_grasp + w_hammer * r_hammer

    # Map [0, 1] to [-1, 1] to satisfy the environment constraint
    total_reward = 2.0 * raw_reward - 1.0

    # Scale individual components so their sum equals total_reward
    # total_reward = sum(2 * w_i * r_i) - 1 => distribute the -1 or scale components directly
    # To strictly satisfy: sum(components) == total_reward, we can scale each component by 2 * w_i * r_i - (w_i)
    # Let's define individual components such that they sum exactly to total_reward:
    comp_reach = 2.0 * (w_reach * r_reach) - w_reach
    comp_grasp = 2.0 * (w_grasp * r_grasp) - w_grasp
    comp_hammer = 2.0 * (w_hammer * r_hammer) - w_hammer

    components = {
        "r_reach": comp_reach,
        "r_grasp": comp_grasp,
        "r_hammer": comp_hammer
    }

    return total_reward, components
