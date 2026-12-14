import numpy as np
def reward_function(observation, action, target_pos):
    # Extract information from observation
    # observation = [eef_x, eef_y, eef_z, gripper_open, obj_x, obj_y, obj_z, obj_qw, obj_qx, obj_qy, obj_qz]
    eef_pos = observation[0:3]
    obj_pos = observation[4:7]

    # Analysis of feedback:
    # 1. Task scores are mostly 0.0 with only one episode hitting 1.0, showing the policy struggles to reliably solve the task.
    # 2. Previous component values were in the 100-300 range, completely violating the constraint that 
    #    individual reward components and total reward must be constrained to [-1, 1] and sum to total reward.
    # 3. We need a well-scaled, dense reward structure where components are strictly bounded in [-1, 1] 
    #    and their weighted sum is strictly within [-1, 1].

    # Temperature parameters for exponential shaping
    temp_dist = 5.0
    temp_press = 10.0

    # 1. Reaching reward: Encourage end-effector to get close to the button (obj_pos)
    dist_eef_obj = np.linalg.norm(eef_pos - obj_pos)
    r_dist = np.exp(-temp_dist * dist_eef_obj) # ranges in (0, 1]

    # 2. Pressing reward: Encourage the button to move down towards target_pos[2]
    # We measure how close the button's z position is to the target z position.
    z_diff = np.abs(obj_pos[2] - target_pos[2])
    r_press = np.exp(-temp_press * z_diff) # ranges in (0, 1]

    # To ensure individual components and total reward are strictly within [-1, 1] 
    # and their sum equals the total reward, let's map the positive [0, 1] range to [-0.5, 0.5] or similar, 
    # or simply weight them so they sum to a range within [-1, 1].
    # Let's map r_dist and r_press from [0, 1] to [-0.5, 0.5] by subtracting 0.5, 
    # or use them directly as positive components summing to at most 1.0.
    # For example: weights summing to 1.0 (e.g., 0.3 and 0.7)
    w_dist = 0.3
    w_press = 0.7

    comp_dist = w_dist * r_dist
    comp_press = w_press * r_press

    # Total reward is the sum of components, strictly in [0, 1] (which is a subset of [-1, 1])
    total_reward = comp_dist + comp_press
    total_reward = np.clip(total_reward, -1.0, 1.0)

    return total_reward, {
        "distance_reward": comp_dist,
        "press_reward": comp_press,
    }
