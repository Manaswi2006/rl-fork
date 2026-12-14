import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function for pressing a red button down completely from top to bottom.
    
    Feedback analysis:
    1. Task score is almost entirely 0 (only 1 success out of 50 episodes), meaning the agent is not learning to complete the task effectively.
    2. Previously, reward components had large magnitudes (150-200+), violating the [-1, 1] constraint and overwhelming learning.
    3. We need a tightly bounded reward function in [-1, 1] where components clearly guide the agent from reaching to pressing.
    """
    
    # Extract states
    eef_pos = observation[0:3]
    obj_pos = observation[4:7]
    
    # Temperature parameters for exponential scaling
    temp_reach = 5.0
    temp_press = 10.0
    
    # 1. Reaching component: encourage end-effector to get close to the button position
    dist_to_obj = np.linalg.norm(eef_pos - obj_pos)
    reach_reward = np.exp(-temp_reach * dist_to_obj) # Range (0, 1]
    
    # 2. Pressing component: encourage button to move downwards towards target_pos[2]
    # target_pos[2] is the fully pressed z-coordinate of the button.
    # As obj_pos[2] approaches target_pos[2], this reward approaches 1.
    z_error = np.abs(obj_pos[2] - target_pos[2])
    press_reward = np.exp(-temp_press * z_error) # Range (0, 1]
    
    # Combine rewards into a well-balanced total reward within [-1, 1]
    # Let's scale them so their maximum sum is 1.0 (or close to it)
    # When far: low reach, low press -> total near 0
    # When close and pressed: high reach, high press -> total near 1.0
    
    w_reach = 0.3
    w_press = 0.7
    
    comp_reach = w_reach * reach_reward
    comp_press = w_press * press_reward
    
    # Optional sparse bonus for completing the task (when button is very close to target pos)
    task_complete = int(z_error < 0.01)
    comp_bonus = 0.05 * task_complete
    
    total_reward = comp_reach + comp_press + comp_bonus
    
    # Ensure strict bounds in [-1, 1]
    total_reward = np.clip(total_reward, -1.0, 1.0)
    
    # Adjust components to sum precisely to total_reward if needed, 
    # or keep them as individual tracked metrics whose sum equals total_reward.
    # Let's make sum(components) == total_reward:
    # We can assign comp_bonus into one of them or make it a separate component.
    # Let's include comp_bonus explicitly:
    
    return total_reward, {
        "reach_reward": comp_reach,
        "press_reward": comp_press,
        "bonus_reward": comp_bonus,
    }
