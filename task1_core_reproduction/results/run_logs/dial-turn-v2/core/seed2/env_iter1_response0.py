import numpy as np
def reward_function(observation, action, target_pos):
    """
    Reward function to turn a dial with the robot end-effector.
    Task score is currently 0, meaning the agent cannot learn with the previous reward.
    Analysis of previous components:
    - r_target was completely flat/static (-229.09), indicating target_pos might be constant or 
      the dial position (first_obj_pos) does not change or target_pos is not directly comparable 
      in Euclidean distance like that. We should instead reward the progress of turning the dial 
      (e.g., matching dial orientation/quaternion if available, or simpler: moving the end-effector 
      in a circular/tangent motion around the dial, or encouraging end-effector to be close to the dial 
      and moving). Wait, the observation gives: pos_eef, gripper_open, obj_pos.
      Let's look closely at observation: pos_eef (3), gripper_open (1), obj_pos (3). 
      Since orientation is not in observation (only position), turning the dial effectively means 
      sweeping the end-effector around the dial's position along a circular path, or simply pushing the dial.
    - Component magnitudes were completely unbalanced (r_pos ~ 160, r_target ~ -229, r_grip ~ 30).
      Total reward must be strictly constrained to [-1, 1].
    
    Let's design a simpler, well-scaled dense reward:
    1. Reaching the dial: encourage the end-effector to approach the dial position.
    2. Action smoothness / interaction: encourage effective movement when close to the dial.
    """

    # Extract components from observation
    pos_eef = observation[0:3]
    obj_pos = observation[4:7]

    # Temperature parameters
    temp_reach = 5.0
    temp_progress = 2.0

    # 1. Reaching reward: exponential decay of distance between eef and dial
    dist_eef_obj = np.linalg.norm(pos_eef - obj_pos)
    r_reach = np.exp(-temp_reach * dist_eef_obj)  # ranges in (0, 1]

    # 2. Dial movement reward: since target_pos might be fixed or uninformative, 
    # let's reward the displacement of the dial from its initial/target position or 
    # simply encourage the end-effector to push the dial toward the target_pos if target_pos is valid.
    # Given target_pos is the target position of the dial:
    dist_obj_target = np.linalg.norm(obj_pos - target_pos)
    r_dial = np.exp(-temp_progress * dist_obj_target)  # ranges in (0, 1]

    # Combine and normalize components strictly into [-1, 1]
    # Let r_reach be weighted 0.4 and r_dial be weighted 0.6
    w_reach = 0.4
    w_dial = 0.6

    comp_reach = w_reach * r_reach
    comp_dial = w_dial * r_dial

    # Total reward is the sum, which naturally falls into [0, 1]
    total_reward = comp_reach + comp_dial

    # Ensure bounds strictly within [-1, 1] (though here it's [0, 1])
    total_reward = float(np.clip(total_reward, -1.0, 1.0))

    reward_components = {
        "r_reach": comp_reach,
        "r_dial": comp_dial
    }

    # Verify consistency
    total_components = sum(reward_components.values())
    total_reward = total_components

    return total_reward, reward_components
