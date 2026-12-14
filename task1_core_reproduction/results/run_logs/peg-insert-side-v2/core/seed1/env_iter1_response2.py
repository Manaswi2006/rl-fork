import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function based on feedback analysis:
    - Task scores were constantly 0.0, indicating the agent never completed the insertion.
    - Previous component scaling/rescaling logic created massive negative numbers and complex re-scaling artifacts.
    - We simplify and design a smooth, dense reward structure directly summing components bounded within small ranges, strictly enforcing the total reward to be within [-1, 1] and the component sum to equal the total reward.
    """
    
    # Unpack observation components
    eef_pos = np.array(observation[0:3])
    gripper_open = observation[3]  # normalized [0,1], 0 means closed, 1 means open
    obj_pos = np.array(observation[4:7])
    
    # Compute peg_head_position relative to peg position
    peg_head_pos = obj_pos + np.array([-0.12, 0.0, 0.0])
    
    # Component 1: Distance from End-Effector to Peg Head (Encourages reaching/grasping the peg)
    dist_eef_peg = np.linalg.norm(eef_pos - peg_head_pos)
    temp_eef = 5.0
    r_eef_peg = np.exp(-temp_eef * dist_eef_peg)  # Range (0, 1]
    
    # Component 2: Distance from Peg Head to Hole/Target Position (Encourages inserting the peg)
    dist_peg_hole = np.linalg.norm(peg_head_pos - target_pos)
    temp_hole = 3.0
    r_peg_hole = np.exp(-temp_hole * dist_peg_hole)  # Range (0, 1]
    
    # Component 3: Gripper action penalty / shaping
    # Encourage closing the gripper when close to the peg
    r_grasp = (1.0 - gripper_open) * r_eef_peg  # Higher when close to peg AND gripper is closed
    
    # Weight the components such that their maximum possible sum fits nicely in [-1, 1]
    # Let's use weights that sum to 1.0, and map from [0, 1] to [-1, 1] or keep them naturally balanced.
    # To ensure the total reward is strictly in [-1, 1]:
    w_eef = 0.3
    w_hole = 0.5
    w_grasp = 0.2
    
    comp_eef = w_eef * r_eef_peg
    comp_hole = w_hole * r_peg_hole
    comp_grasp = w_grasp * r_grasp
    
    # Sum components to get total reward (naturally bounded in [0, 1] since weights sum to 1 and components are in [0, 1])
    total_reward = comp_eef + comp_hole + comp_grasp
    
    # Shift to [-1, 1] range to utilize the full range as requested
    total_reward = 2.0 * total_reward - 1.0
    
    # Scale individual components so their sum exactly matches the shifted total reward
    # Each component is scaled linearly to preserve exact additivity.
    c_eef_scaled = 2.0 * comp_eef - w_eef
    c_hole_scaled = 2.0 * comp_hole - w_hole
    c_grasp_scaled = 2.0 * comp_grasp - w_grasp
    
    components = {
        "reward_eef_to_peg": c_eef_scaled,
        "reward_peg_to_hole": c_hole_scaled,
        "reward_grasp": c_grasp_scaled
    }
    
    return total_reward, components
