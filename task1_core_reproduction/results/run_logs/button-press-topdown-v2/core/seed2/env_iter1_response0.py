import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for pressing a red button down completely from top to bottom.
    
    Observation components:
    - eef_pos: observation[0:3] (3D Cartesian position of end-effector)
    - gripper_open: observation[3] (normalized gripper measurement)
    - obj_pos: observation[4:7] (3D position of the button)
    - obj_quat: observation[7:11] (quaternion of the button)
    
    Action components:
    - action: [delta_x, delta_y, delta_z, gripper_torque]
    """
    
    # Extract states
    eef_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Analysis of previous run:
    # 1. press_reward was always 0.0 because button movement was hard to trigger or target_pos[2] - obj_pos[2] was negative/zero.
    # 2. distance_reward and gripper_reward were summed across huge trajectory lengths without per-step scaling, 
    #    leading to unnormalized, huge component values.
    # 3. Total reward must be in [-1, 1] and nicely bounded per step.
    
    # --- Component 1: Reaching the button (End-effector to Button distance) ---
    dist = np.linalg.norm(eef_pos - obj_pos)
    temp_reach = 10.0
    # Exponential decay reward for reaching the button (bounded in [0, 1])
    r_reach = np.exp(-temp_reach * dist)
    
    # --- Component 2: Pressing depth (Button moving down towards target_pos) ---
    # The button starts at some initial z and moves down towards target_pos[2]
    # Let's measure how close the button's z position is to the target_pos z position
    press_error = np.abs(obj_pos[2] - target_pos[2])
    temp_press = 5.0
    r_press = np.exp(-temp_press * press_error)
    
    # --- Component 3: Alignment (End-effector directly above the button before pressing down) ---
    # xy-alignment between eef and button
    xy_dist = np.linalg.norm(eef_pos[:2] - obj_pos[:2])
    temp_align = 10.0
    r_align = np.exp(-temp_align * xy_dist)
    
    # Combine components with proper weights such that total reward is bounded in [-1, 1]
    # When far away: r_reach is small, r_align small, r_press small.
    # When close and pressing: r_reach -> 1, r_align -> 1, r_press -> 1.
    # We want a sparse/shaped reward structure that cleanly maps progress.
    
    # Let's define weights that sum to 1.0 (or total reward directly scaled)
    w_reach = 0.3
    w_align = 0.3
    w_press = 0.4
    
    total_reward = (w_reach * r_reach) + (w_align * r_align) + (w_press * r_press)
    
    # Ensure strict bounds in [-1, 1]
    total_reward = np.clip(total_reward, 0.0, 1.0)
    
    # Scale individual components so their sum equals total_reward
    comp_reach = w_reach * r_reach
    comp_align = w_align * r_align
    comp_press = w_press * r_press

    return total_reward, {
        "reach_reward": comp_reach,
        "align_reward": comp_align,
        "press_reward": comp_press,
    }
