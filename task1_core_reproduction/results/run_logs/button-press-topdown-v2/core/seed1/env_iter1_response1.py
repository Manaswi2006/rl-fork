import numpy as np
def reward_function(observation, action, target_pos):
    # Extract information from observation
    # observation = [eef_x, eef_y, eef_z, gripper_open, obj_x, obj_y, obj_z, obj_qw, obj_qx, obj_qy, obj_qz]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]

    # Analysis of previous feedback:
    # 1. Task score is mostly 0, meaning the agent rarely fully presses the button.
    # 2. press_reward was always 0 because target_pos[2] - obj_pos[2] was likely negative or zero (button didn't move downward relative to target_pos). We need a dense shaping reward that guides the end-effector to the button FIRST, then pushes the button down.
    # 3. distance_reward had huge positive values (in the hundreds) because we used np.tanh without bounds or scaling summing correctly, or it was unscaled. The total reward must be constrained to [-1, 1] and the sum of components must equal total reward.
    # 4. gripper_reward had large negative values. We need proper scaling so all components are well-bounded and properly weighted.

    # Temperature parameters for exponential scaling
    temp_reach = 2.0
    temp_press = 5.0

    # Component 1: Reaching reward (encourage end-effector to get close to the top of the button)
    # Define target pre-press position slightly above the button/target_pos
    eef_to_obj_dist = np.linalg.norm(eef_pos - obj_pos)
    r_reach = np.exp(-temp_reach * eef_to_obj_dist)  # ranges from (0, 1]

    # Component 2: Pressing reward (encourage button to move downwards towards target_pos)
    # Measure distance between current button position z and target_pos z
    # target_pos[2] is presumably the fully pressed down z position or target location
    press_depth = max(0.0, obj_pos[2] - target_pos[2])  # assuming target_pos[2] is lower than initial obj_pos[2]
    # Wait, if initial obj_pos[2] is higher and target_pos[2] is lower:
    # Actually, initial obj_pos[2] - current obj_pos[2] measures how much it has been pushed down!
    # Let's use the displacement of the button along z: diff = initial_z - current_z. 
    # Since we don't have initial_z explicitly stored, we can measure distance from current obj_pos to target_pos:
    # If target_pos is the final pressed position, then decreasing distance to target_pos[2] in z-axis is key.
    z_diff = abs(obj_pos[2] - target_pos[2])
    r_press = np.exp(-temp_press * z_diff)  # ranges from (0, 1]

    # Component 3: Alignment penalty / xy alignment to ensure eef is directly above the button before pushing
    xy_dist = np.linalg.norm(eef_pos[:2] - obj_pos[:2])
    r_alignment = np.exp(-3.0 * xy_dist)

    # Combine components with strict weighting so total reward is within [-1, 1]
    # We want sum of components = total_reward. Let's make individual components sum directly to total reward.
    # Weights: w_reach + w_press + w_align = 1.0 (or scaled down)
    w_reach = 0.3
    w_press = 0.5
    w_align = 0.2

    comp_reach = w_reach * r_reach
    comp_press = w_press * r_press
    comp_align = w_align * r_alignment

    total_reward = comp_reach + comp_press + comp_align
    # Ensure total reward is strictly within [-1, 1]
    total_reward = np.clip(total_reward, -1.0, 1.0)

    return total_reward, {
        "reach_reward": comp_reach,
        "press_reward": comp_press,
        "alignment_reward": comp_align,
    }
