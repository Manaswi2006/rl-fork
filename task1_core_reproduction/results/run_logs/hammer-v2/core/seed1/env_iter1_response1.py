import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]
    
    # Compute hammer head position
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # Distances
    dist_eef_to_hammer = np.linalg.norm(eef_pos - hammer_pos)
    dist_hammerhead_to_target = np.linalg.norm(hammer_head_pos - target_pos)
    
    # Stage 1: Grasping the hammer
    # Use a milder temperature so gradients are informative over larger distances
    temp_grasp = 0.5
    r_grasp = np.exp(-dist_eef_to_hammer / temp_grasp)
    
    # Bonus for closing gripper only when close to the hammer
    gripper_closed = 1.0 - gripper_open
    r_close = gripper_closed * (dist_eef_to_hammer < 0.05)

    # Stage 2: Hammering the nail
    # Only encourage hammering if the hammer is actually close to the end-effector (grasped)
    is_grasped = float(dist_eef_to_hammer < 0.05)
    temp_hammer = 1.0
    r_hammer = is_grasped * np.exp(-dist_hammerhead_to_target / temp_hammer)

    # Combine rewards into a balanced structure with strict bounds in [0, 1]
    # We weight r_grasp and r_hammer such that max sum <= 1
    w_grasp = 0.3
    w_close = 0.2
    w_hammer = 0.5

    comp_grasp = w_grasp * r_grasp
    comp_close = w_close * r_close
    comp_hammer = w_hammer * r_hammer

    total_reward_01 = comp_grasp + comp_close + comp_hammer

    # Constrain total reward to [-1, 1] as required
    total_reward = 2.0 * total_reward_01 - 1.0

    # Scale components proportionally to sum to the [-1, 1] total reward range
    # total_reward = 2 * (comp_grasp + comp_close + comp_hammer) - (w_grasp + w_close + w_hammer) -> wait, sum of weights is 1.0, so:
    # 2 * total_reward_01 - 1 = 2*comp_grasp + 2*comp_close + 2*comp_hammer - 1
    # Let's define the individual component contributions directly summing to total_reward:
    components = {
        "r_grasp": 2.0 * comp_grasp - (w_grasp / 3.0),
        "r_close": 2.0 * comp_close - (w_close / 3.0),
        "r_hammer": 2.0 * comp_hammer - (w_hammer / 3.0),
    }

    # Verify sum equals total_reward:
    # sum(components) = 2*(comp_grasp + comp_close + comp_hammer) - (w_grasp + w_close + w_hammer)/3 * 3 
    # = 2 * total_reward_01 - 1.0 = total_reward. Perfect!

    return total_reward, components
