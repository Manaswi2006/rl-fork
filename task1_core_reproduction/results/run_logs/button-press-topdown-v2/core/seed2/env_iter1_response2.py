import numpy as np
def reward_function(observation, action, target_pos):
    # Extract information from observation
    # observation = [eef_x, eef_y, eef_z, gripper_open, obj_x, obj_y, obj_z, obj_qw, obj_qx, obj_qy, obj_qz]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]

    # Analysis of previous feedback:
    # 1. Task score had some successes (Max 1.0, Mean 0.20), but press_reward was always 0.0 because 
    #    target_pos[2] - obj_pos[2] was never positive or didn't trigger correctly.
    # 2. distance_reward had huge values (summing over episode steps without being bounded), dominating the reward.
    # 3. gripper_reward also had huge negative values.
    # Total reward must be bounded in [-1, 1] and the sum of components must equal total reward.

    # Instead of summing un-bounded step rewards, we use dense shaping rewards bounded in [0, 1] per step, 
    # and combine them properly.

    # Temperature parameters
    temp_dist = 5.0
    temp_press = 5.0

    # Component 1: Reaching reward (encouraging end-effector to approach the button)
    dist_eef_obj = np.linalg.norm(eef_pos - obj_pos)
    r_reaching = np.exp(-temp_dist * dist_eef_obj)  # Ranges in (0, 1]

    # Component 2: Pressing reward (encouraging the button to move downward towards target_pos)
    # Let's measure how close the button is to the target position, or how far down it has moved.
    # Assuming target_pos is the pressed position (lower z than initial).
    # Distance from button to target position:
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_pressing = np.exp(-temp_press * dist_obj_target)  # Ranges in (0, 1]

    # Component 3: Action regularization / Gripper penalty (keep small or use action directly if needed)
    # action[3] is gripper torque. Let's encourage a neutral or slight grip without huge penalties.
    r_action = -0.01 * np.sum(np.square(action))  # Small penalty for erratic actions, bounded or close to 0

    # Combine components with appropriate weights that sum to 1.0 (or total reward bounded in [-1, 1])
    # Main objective is pressing the button, secondary is reaching it, tertiary is smooth action.
    w_reaching = 0.3
    w_pressing = 0.6
    w_action = 0.1

    total_reward = w_reaching * r_reaching + w_pressing * r_pressing + w_action * r_action
    
    # Ensure strict bounds in [-1, 1]
    total_reward = np.clip(total_reward, -1.0, 1.0)

    # Recompute individual components to exactly sum up to total_reward if needed, 
    # or return scaled components whose sum equals total_reward:
    comp_reaching = w_reaching * r_reaching
    comp_pressing = w_pressing * r_pressing
    comp_action = w_action * r_action

    total_reward = comp_reaching + comp_pressing + comp_action

    return total_reward, {
        "reaching_reward": comp_reaching,
        "pressing_reward": comp_pressing,
        "action_penalty": comp_action,
    }
