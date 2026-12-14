import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]
    hammer_quat = observation[7:11]

    # Compute hammer head position
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # Distances
    dist_eef_to_hammer = np.linalg.norm(eef_pos - hammer_pos)
    dist_hammerhead_to_target = np.linalg.norm(hammer_head_pos - target_pos)

    # Progression logic / Staged reward structure:
    # Stage 1: Reach the hammer and close the gripper.
    # We use a much gentler exponential slope (larger temperature) so the gradient is informative from far away.
    temp_reach = 0.5
    r_reach = np.exp(-dist_eef_to_hammer / temp_reach)
    
    # Gripper closure bonus when close to the hammer
    gripper_closed = 1.0 - gripper_open  # 1 when closed, 0 when open
    r_grasp = r_reach * (0.5 + 0.5 * gripper_closed)

    # Stage 2: Once the hammer is lifted/near the target, push the hammer head to the target position.
    # Only activate hammering reward significantly when the hammer has been grasped (e.g. eef is very close to hammer)
    is_grasped = float(dist_eef_to_hammer < 0.05)
    
    temp_hammer = 1.0
    r_hammer_raw = np.exp(-dist_hammerhead_to_target / temp_hammer)
    r_hammer = is_grasped * r_hammer_raw

    # Combine rewards into a strictly bounded range [0, 1]
    # 30% weight on grasping/reaching, 70% weight on hammering the nail
    total_reward_unscaled = 0.3 * r_grasp + 0.7 * r_hammer

    # Map from [0, 1] to [-1, 1] to satisfy the environment requirements
    total_reward = 2.0 * total_reward_unscaled - 1.0

    # Individual components scaled correspondingly to sum up exactly to total_reward
    comp_grasp = 2.0 * (0.3 * r_grasp) - 0.5
    comp_hammer = 2.0 * (0.7 * r_hammer) - 0.5

    components = {
        "r_grasp": comp_grasp,
        "r_hammer": comp_hammer,
    }

    return total_reward, components
