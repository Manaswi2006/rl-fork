import numpy as np
def reward_function(observation, action, target_pos):
    # Extract information from observation
    # observation = [eef_x, eef_y, eef_z, gripper_open, obj_x, obj_y, obj_z, obj_qw, obj_qx, obj_qy, obj_qz]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]

    # Analysis of previous feedback:
    # 1. press_reward was completely 0.0 because obj_pos[2] never reached below target_pos[2]. 
    #    The button position in z needs to be measured relative to its initial position or directly tracked as it moves.
    # 2. distance_reward and gripper_reward values were in the hundreds (e.g., 400+, -400+), completely overshadowing 
    #    any other signal and violating the [-1, 1] constraint for individual components / total reward.
    # 3. Task score was mostly 0 with rare successes, showing the agent struggled to coordinate getting to the button 
    #    and pushing it down.

    # Temperature parameters
    temp_dist = 2.0
    temp_press = 5.0

    # 1. Reaching reward: Encourage end-effector to get close to the button (above it or at it)
    # Target approach: End-effector should move to the button position.
    dist_eef_obj = np.linalg.norm(eef_pos - obj_pos)
    # Exponential decay for smooth distance reward in range [0, 1]
    r_dist = np.exp(-temp_dist * dist_eef_obj)

    # 2. Pressing reward: Encourage the button itself to move downwards towards target_pos
    # Let's measure progress based on how far the button has moved along the z-axis towards target_pos[2].
    # Assuming initial button z is higher than target_pos[2] (e.g., initial z = 0.3, target z = 0.25)
    # As obj_pos[2] decreases towards target_pos[2], this reward increases.
    press_progress = target_pos[2] - obj_pos[2] # If target is lower, or vice versa. Let's use absolute difference reduction:
    # Actually, if target_pos is the final pressed position (lower z):
    # Progress = initial_z - obj_z, but since initial_z isn't in observation, we can reward lower obj_z relative to a reference.
    # Let's reward directly when obj_pos[2] is close to target_pos[2].
    z_diff = np.abs(obj_pos[2] - target_pos[2])
    r_press = np.exp(-temp_press * z_diff)

    # Combine rewards such that each component is strictly bounded, well-scaled, and sums to a total in [-1, 1].
    # We can weight them equally or prioritize pressing when close.
    # To keep total reward strictly in [-1, 1]:
    # Let's make the components sum directly to the total reward by scaling their weights to sum to 1.
    w_dist = 0.4
    w_press = 0.6

    comp_dist = w_dist * r_dist
    comp_press = w_press * r_press

    total_reward = comp_dist + comp_press
    total_reward = np.clip(total_reward, -1.0, 1.0)

    return total_reward, {
        "distance_reward": comp_dist,
        "press_reward": comp_press,
    }
