import numpy as np
def reward_function(observation, action, target_pos):
    # Extract information from observation
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    obj_pos = observation[4:7]
    
    # Analysis of previous run:
    # 1. Task scores are 0.0, meaning the agent never successfully completes the task.
    # 2. distance_reward and gripper_reward had huge magnitudes (hundreds), completely drowning out press_reward.
    # 3. We need a well-scaled, stage-based or dense reward guiding the end-effector to the button first,
    #    then pushing the button down, and properly bounded to [-1, 1].

    # Stage 1: Reaching the button (EEF to button distance)
    dist_eef_obj = np.linalg.norm(eef_pos - obj_pos)
    temp_dist = 2.0
    r_dist = np.exp(-temp_dist * dist_eef_obj)  # ranges from 0 to 1, peaks when EEF is at the button

    # Stage 2: Pressing the button down towards the target position
    # The button starts higher and goes down along the z-axis.
    # target_pos is the pressed-down position of the button.
    # Let's measure how close the button is to its target z position.
    button_z_diff = abs(obj_pos[2] - target_pos[2])
    temp_press = 5.0
    r_press = np.exp(-temp_press * button_z_diff)  # ranges from 0 to 1, peaks when button reaches target_pos

    # Combine rewards into a staged progression:
    # Once close to the button, pressing becomes the primary objective.
    # To keep total reward strictly within [-1, 1] and nicely balanced:
    # We can average or weight them properly so their sum is within [-1, 1].
    
    # Let's scale components so their sum is bounded in [-1, 1]:
    # e.g., r_dist contributes up to 0.4, r_press contributes up to 0.6.
    # Or even simpler, map a combined potential to a [-1, 1] range using tanh or scaling.
    
    # Let's use a multiplicative or well-weighted sum:
    # When far: r_dist guides the arm.
    # When close: r_press takes over.
    
    w_dist = 0.3
    w_press = 0.7

    total_reward = (w_dist * r_dist) + (w_press * r_press)
    
    # Since r_dist and r_press are in [0, 1] and weights sum to 1.0, 
    # total_reward is naturally in [0, 1]. 
    # To center or allow a negative baseline for missing the button, 
    # we can optionally shift, but staying in [0, 1] is valid and stable for RL.
    # Let's ensure strict compliance with bounds:
    total_reward = np.clip(total_reward, 0.0, 1.0)

    # Individual components must sum up to total_reward:
    comp_dist = w_dist * r_dist
    comp_press = w_press * r_press

    return total_reward, {
        "comp_dist": comp_dist,
        "comp_press": comp_press,
    }
