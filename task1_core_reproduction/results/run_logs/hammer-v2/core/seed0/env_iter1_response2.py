import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for grasping a hammer and hammering a nail to the target position.
    The total reward is constrained to [-1, 1], and the sum of the components equals the total reward.
    """
    # Unpack observation
    # observation = [eef_x, eef_y, eef_z, gripper_open_norm, hammer_x, hammer_y, hammer_z, hammer_quat_w, ...]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]

    # Hammer head position relative to hammer base
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # 1. Reaching/Grasping Phase
    # Distance from end-effector to hammer
    dist_eef_hammer = np.linalg.norm(eef_pos - hammer_pos)
    
    # Temperature parameter for reaching reward
    temp_reach = 0.5
    r_reach = np.exp(-dist_eef_hammer / temp_reach)

    # Gripper closure incentive when close to the hammer
    # Encourages closing the gripper (gripper_open close to 0) when near the hammer
    gripper_closed = 1.0 - gripper_open
    r_grasp = r_reach * gripper_closed

    # 2. Hammering Phase
    # Distance from hammer head to target nail position
    dist_hammer_target = np.linalg.norm(hammer_head_pos - target_pos)

    # Temperature parameter for hammering reward
    temp_hammer = 0.3
    r_hammer = np.exp(-dist_hammer_target / temp_hammer)

    # 3. Sequencing / Progressive Shaping
    # Only reward hammering heavily if the hammer has been lifted or approached, 
    # but to keep it simple and robust, we use a weighted combination where grasping enables hammering.
    # We can also add a condition: if the hammer is close to the eef, weight hammering more.
    has_grasped = float(dist_eef_hammer < 0.05)
    
    # Balance components so magnitudes are comparable and well-scaled
    # r_grasp ranges [0, 1], r_hammer ranges [0, 1]
    weight_grasp = 0.3
    weight_hammer = 0.7

    # Total unscaled reward in [0, 1]
    total_unscaled = weight_grasp * r_grasp + weight_hammer * (has_grasped * r_hammer + (1 - has_grasped) * 0.0)

    # Map total reward from [0, 1] to [-1, 1] via linear transformation: 2 * x - 1
    total_reward = 2.0 * total_unscaled - 1.0

    # Individual components scaled consistently such that their sum equals total_reward
    comp_grasp = 2.0 * (weight_grasp * r_grasp) - (weight_grasp)
    comp_hammer = 2.0 * (weight_hammer * (has_grasped * r_hammer)) - (weight_hammer)

    components = {
        "r_grasp": comp_grasp,
        "r_hammer": comp_hammer
    }

    return total_reward, components
