import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function based on policy feedback.
    Feedback analysis:
    - Task score is 0.0 (task not solved, policy needs stronger guidance).
    - Previous component magnitudes were poorly scaled and inconsistent with the [-1, 1] sum constraint.
    - We will design simpler, tightly-bounded reward components whose sum strictly lies in [-1, 1].
    """
    
    # Unpack observation components
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # [0, 1], 0 is closed, 1 is open
    obj_pos = np.array(observation[4:7])
    
    # Compute peg head position
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # 1. Reaching the peg head: distance from eef to peg head
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_reach = 5.0
    r_reach = np.exp(-temp_reach * dist_eef_peg)  # in (0, 1]
    
    # 2. Grasping reward: encourage closing gripper when close to peg
    is_close = np.exp(-5.0 * dist_eef_peg)
    r_grasp = is_close * (1.0 - gripper_open)  # in [0, 1]
    
    # 3. Insertion reward: distance from peg head to hole target position
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_insert = 3.0
    r_insert = np.exp(-temp_insert * dist_peg_hole)  # in (0, 1]
    
    # Combine progressively or via weighted sum, keeping total reward in [-1, 1].
    # Let's use a weighted combination of components scaled to [-0.33, 0.33] each, summing to [-1, 1].
    # Or more simply: total reward = r_reach * 0.2 + r_grasp * 0.3 + r_insert * 0.5 mapped to [-1, 1].
    
    w_reach = 0.2
    w_grasp = 0.3
    w_insert = 0.5
    
    raw_combined = w_reach * r_reach + w_grasp * r_grasp + w_insert * r_insert  # range (0, 1]
    
    # Map raw_combined from [0, 1] to [-1, 1]
    reward = 2.0 * raw_combined - 1.0
    reward = np.clip(reward, -1.0, 1.0)
    
    # Define individual reward components such that their sum equals the total reward exactly.
    comp_reach = w_reach * (2.0 * r_reach - 1.0)
    comp_grasp = w_grasp * (2.0 * r_grasp - 1.0)
    comp_insert = w_insert * (2.0 * r_insert - 1.0)
    
    components = {
        "reward_reach": comp_reach,
        "reward_grasp": comp_grasp,
        "reward_insert": comp_insert
    }
    
    return reward, components
