import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for pressing a red button down completely.
    
    Feedback analysis from previous iteration:
    - Task scores: mostly 0.0 with occasional 1.0 (sparse success, policy struggles).
    - press_reward: constantly 0.0. This means the button's z-position relative to target_pos never satisfied the condition or didn't change as expected, OR the scale/formulation was completely flat. Let's reformulate it to give dense shaping based on the continuous distance between the end-effector and the button, and between the button and its pressed target depth.
    - distance_reward: values in the hundreds (e.g. 400+), massively outscaling everything else because it was unscaled per-step summation without bounds. This completely drowned out other signals.
    - gripper_reward: negative hundreds, also completely unscaled.
    
    Correction Strategy:
    1. Scale all individual reward components strictly into bounded ranges (e.g., [0, 1] or [-0.3, 0.3]) so their sum naturally stays within [-1, 1].
    2. Replace the dead `press_reward` with a well-shaped distance reward:
       - Stage 1: End-effector reaches the top of the button.
       - Stage 2: End-effector pushes the button down toward target_pos.
    3. Make sure total reward sum matches the components exactly and is clipped to [-1, 1].
    """
    
    # Extract information from observation
    # observation = [eef_x, eef_y, eef_z, gripper_open, obj_x, obj_y, obj_z, obj_qw, obj_qx, obj_qy, obj_qz]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]

    # Temperature parameters for exponential shaping
    temp_eef_btn = 5.0
    temp_press = 5.0

    # Component 1: Reach the button (End-effector to Button distance)
    # Target is for eef to be right above/at the button position
    dist_eef_btn = np.linalg.norm(eef_pos - obj_pos)
    r_reach = np.exp(-temp_eef_btn * dist_eef_btn)  # ranges from 0 to 1

    # Component 2: Press the button down (Button z position towards target_pos z)
    # As the button is pushed down, obj_pos[2] decreases towards target_pos[2].
    # Let's measure progress from the initial/current button z down to target z.
    # Assuming target_pos[2] is lower than the unpressed button z.
    press_progress = obj_pos[2] - target_pos[2]  # positive when above target, 0 or negative when reached/passed
    # We want obj_pos[2] to match target_pos[2]. 
    # Let's use a Gaussian/exponential kernel on the vertical displacement:
    vert_error = abs(obj_pos[2] - target_pos[2])
    r_press = np.exp(-temp_press * vert_error)  # ranges from 0 to 1

    # Component 3: Action / Gripper penalty (Encourage stable gripping/torque or keeping gripper closed)
    # action[3] is the gripper torque. Let's gently encourage stable interaction.
    r_action = -0.1 * np.abs(action[3])  # small penalty for erratic torque, ranges [-0.1, 0]

    # Combine components with appropriate weighting to sum up to a [-1, 1] range
    # Weights sum to 1.0 (or less)
    w_reach = 0.4
    w_press = 0.5
    w_action = 0.1

    r_reach_weighted = w_reach * r_reach
    r_press_weighted = w_press * r_press
    r_action_weighted = w_action * r_action

    total_reward = r_reach_weighted + r_press_weighted + r_action_weighted
    total_reward = np.clip(total_reward, -1.0, 1.0)

    return total_reward, {
        "r_reach": r_reach_weighted,
        "r_press": r_press_weighted,
        "r_action": r_action_weighted,
    }
