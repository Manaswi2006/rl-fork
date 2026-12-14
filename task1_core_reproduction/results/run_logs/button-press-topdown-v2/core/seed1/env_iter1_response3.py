import numpy as np
def reward_function(observation, action, target_pos):
    # Extract information from observation
    # observation = [eef_x, eef_y, eef_z, gripper_open, obj_x, obj_y, obj_z, obj_qw, obj_qx, obj_qy, obj_qz]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]

    # Feedback analysis:
    # 1) Task scores are mostly 0, meaning the agent rarely presses the button down completely.
    # 2) press_reward was always 0 because target_pos[2] - obj_pos[2] might not capture the movement properly or the initial/target z definition didn't match. Let's base the press reward directly on distance from EEF to button, and then button movement towards target_pos.
    # 3) distance_reward and gripper_reward magnitudes were extremely large (~hundreds), completely overshadowing everything else and breaking normalization. 
    # 4) We must normalize all components to a tight range (e.g., [0, 1] or [-0.5, 0.5]) and ensure the sum of individual components equals the total reward, bounded strictly in [-1, 1].

    # Temperature parameters for exponential / tanh scaling
    temp_dist = 2.0
    temp_press = 5.0

    # Component 1: Reaching the button (Distance from EEF to button)
    dist_eef_obj = np.linalg.norm(eef_pos - obj_pos)
    # Using an exponential decay to map distance to [0, 1]
    r_dist = np.exp(-temp_dist * dist_eef_obj)

    # Component 2: Pressing the button down (Button position relative to target or initial)
    # The task is to press the button down. If obj_pos[2] gets closer to target_pos[2], give reward.
    # Let's measure how far the button has moved towards the target depth.
    press_progress = target_pos[2] - obj_pos[2]  # positive as it moves towards/past target
    # Transform using tanh to keep it smoothly bounded between 0 and 1
    r_press = np.tanh(np.clip(press_progress, 0, 0.05) * temp_press)

    # Combine components with proper scaling weights so sum is bounded in [-1, 1]
    # Weight allocation: reaching is important to learn first, pressing is the ultimate goal.
    w_dist = 0.4
    w_press = 0.6

    r_dist_weighted = w_dist * r_dist
    r_press_weighted = w_press * r_press

    total_reward = r_dist_weighted + r_press_weighted
    total_reward = np.clip(total_reward, -1.0, 1.0)

    return total_reward, {
        "r_dist": r_dist_weighted,
        "r_press": r_press_weighted,
    }
