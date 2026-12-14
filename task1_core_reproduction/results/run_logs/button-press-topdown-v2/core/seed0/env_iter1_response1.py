import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for pressing a red button down completely from top to bottom.
    
    Observation space:
    - eef_pos: observation[0:3] (3D Cartesian positions of the end-effector)
    - gripper_open: observation[3] (normalized measurement of how open the gripper is)
    - obj_pos: observation[4:7] (3D position of the button)
    - obj_quat: observation[7:11] (quaternion of the button)
    
    Action space:
    - action: [delta_x, delta_y, delta_z, gripper_torque]
    
    Target position:
    - target_pos: 3D target position of the button
    """
    
    # Extract states
    eef_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Analysis from previous feedback:
    # 1. Task scores are 0, meaning the agent isn't successfully pressing the button.
    # 2. distance_reward and gripper_reward values had huge magnitudes (hundreds), completely dominating the total reward.
    # 3. We need a well-scaled, strictly bounded reward function where components are properly balanced and sum directly to the total reward.
    
    # Component 1: Reaching the button (End-effector to button distance)
    # The agent needs to first approach the button.
    dist_eef_obj = np.linalg.norm(eef_pos - obj_pos)
    temp_reach = 10.0
    r_reach = np.exp(-temp_reach * dist_eef_obj)  # ranges in (0, 1]
    
    # Component 2: Pressing the button down
    # The button starts at an initial height and is pressed downwards along the z-axis towards target_pos[2].
    # Let's measure progress based on how low the button's z coordinate is relative to the target z.
    # Assuming the button moves downwards, lower obj_pos[2] is better.
    press_error = np.abs(obj_pos[2] - target_pos[2])
    temp_press = 5.0
    r_press = np.exp(-temp_press * press_error)  # ranges in (0, 1]
    
    # Combine components with proper weights such that total reward is strictly within [-1, 1]
    # To ensure the sum of individual components equals the total reward, we weight them appropriately.
    w_reach = 0.3
    w_press = 0.7
    
    weighted_reach = w_reach * r_reach
    weighted_press = w_press * r_press
    
    total_reward = weighted_reach + weighted_press
    # Total reward is inherently in [0, 1] because weights sum to 1 and components are in [0, 1].
    total_reward = np.clip(total_reward, -1.0, 1.0)

    return total_reward, {
        "reach_reward": weighted_reach,
        "press_reward": weighted_press,
    }
