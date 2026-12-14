import numpy as np
def reward_function(observation, action, target_pos):
    # Extract information from observation
    # observation = [eef_x, eef_y, eef_z, gripper_open, obj_x, obj_y, obj_z, obj_qw, obj_qx, obj_qy, obj_qz]
    eef_pos = observation[0:3]
    obj_pos = observation[4:7]

    # Analysis of feedback:
    # 1. Task scores are mostly 0 (only 1 success out of 10 evaluation points), indicating the policy struggles.
    # 2. Previous component values were massive (distance ~170, press ~210), completely violating the 
    #    strict [-1, 1] constraint requirement for both individual components and total reward.
    # 3. We need to strictly ensure that individual components are scaled such that their sum 
    #    falls within [-1, 1] at all times.

    # Temperature parameters for exponential scaling
    temp_dist = 5.0
    temp_press = 10.0

    # 1. Reaching reward: Exponential decay of distance between EEF and button
    dist_eef_obj = np.linalg.norm(eef_pos - obj_pos)
    r_dist = np.exp(-temp_dist * dist_eef_obj) # Range (0, 1]

    # 2. Pressing reward: Exponential decay of distance between button and target position
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_press = np.exp(-temp_press * dist_obj_target) # Range (0, 1]

    # Normalize weights so that the sum of weights is <= 1.0, ensuring the total reward stays within [-1, 1].
    w_dist = 0.3
    w_press = 0.7

    comp_dist = w_dist * r_dist
    comp_press = w_press * r_press

    total_reward = comp_dist + comp_press
    total_reward = np.clip(total_reward, -1.0, 1.0)

    return total_reward, {
        "distance_reward": comp_dist,
        "press_reward": comp_press,
    }
