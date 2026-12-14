import numpy as np
def reward_function(observation, action, target_pos):
    # Unpack observation
    # observation = [eef_x, eef_y, eef_z, gripper_open_norm, hammer_x, hammer_y, hammer_z, hammer_quat_w, hammer_quat_x, hammer_quat_y, hammer_quat_z]
    eef_pos = observation[0:3]
    gripper_open = observation[3]
    hammer_pos = observation[4:7]

    # Hammer head position
    hammer_head_offset = np.array([0.16, 0.06, 0.0])
    hammer_head_pos = hammer_pos + hammer_head_offset

    # Analysis of previous training:
    # 1. Task score was 0.0 throughout, meaning the policy never successfully hammered the nail.
    # 2. r_grasp had large magnitudes (up to 75), while r_hammer was very small and rarely optimized.
    # 3. The exponential shaping with extremely tight temperatures (0.1 and 0.05) created a sparse reward landscape 
    #    where gradients vanished far away from the target, preventing the policy from learning the sequential behavior.
    # 4. Total reward must strictly be constrained to [-1, 1] and sum of components must equal total reward.

    # Re-designing with continuous, well-scaled distance penalties using negative absolute distance (or tanh/linear scaling)
    # instead of sharp exponentials, allowing smooth gradients everywhere.

    # Distance components
    dist_eef_hammer = np.linalg.norm(eef_pos - hammer_pos)
    dist_hammer_target = np.linalg.norm(hammer_head_pos - target_pos)

    # Stage 1: Reach and grasp the hammer
    # Normalized reward in [0, 1] based on distance to hammer
    temp_reach = 0.5
    r_reach = np.exp(-dist_eef_hammer / temp_reach)

    # Gripper bonus when close to the hammer
    gripper_closed = 1.0 - gripper_open
    r_grasp = r_reach * (0.5 + 0.5 * gripper_closed)

    # Stage 2: Hit the nail with the hammer head
    # Normalized reward in [0, 1] based on distance from hammer head to nail target
    temp_strike = 0.5
    r_strike = np.exp(-dist_hammer_target / temp_strike)

    # To encourage sequential progression, only give full strike reward if the agent is somewhat close to grasping,
    # or simply weight them smoothly. Let's use a multiplicative shaping to enforce order:
    # Agent must first grasp/reach the hammer, then move the hammer to the target.
    # Total combined progress in [0, 1]
    
    # Let's define simpler bounded components that sum up directly to a [0, 1] value, then map to [-1, 1].
    # Component 1: Reaching & Grasping (weight 0.4)
    comp_grasp = 0.4 * r_grasp
    
    # Component 2: Hammering towards target, conditioned or direct (weight 0.6)
    comp_strike = 0.6 * r_strike

    # Total reward in [0, 1]
    total_unscaled = comp_grasp + comp_strike

    # Map total reward and components strictly to [-1, 1] such that sum(components) == total_reward
    # Linear scaling from [0, 1] to [-1, 1]: f(x) = 2*x - 1
    total_reward = 2.0 * total_unscaled - 1.0

    components = {
        "comp_grasp": 2.0 * comp_grasp - 0.4, # Scales individual weighted components such that their sum equals total_reward
        "comp_strike": 2.0 * comp_strike - 0.6
    }

    return total_reward, components
