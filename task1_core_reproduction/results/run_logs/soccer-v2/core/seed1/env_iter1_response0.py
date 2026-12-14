import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function to move the ball into the goal with the robot end-effector.
    Analysis of previous policy feedback:
    - Task scores: Mean is 0.66, which indicates the policy is making progress but can be improved.
    - Component magnitudes: The previous component values were much larger than the [-1, 1] range constraint 
      (e.g., ball_to_goal component values ~200), meaning they violated the strict reward constraints and 
      were not properly bounded.
    - We will redesign the individual components to be strictly bounded within [-1, 1] individually and in total,
      ensuring that their sum equals the total reward and is bounded in [-1, 1].
    """

    # Extract positions
    end_effector_pos = observation[0:3]
    ball_pos = observation[4:7]

    # Distances
    ball_to_goal_dist = np.linalg.norm(ball_pos - target_pos)
    ee_to_ball_dist = np.linalg.norm(end_effector_pos - ball_pos)

    # Temperature parameters
    temp_goal = 2.0
    temp_ee = 5.0

    # Bounded components in [-0.5, 0] each, summing to [-1, 0]
    # Alternatively, scale them directly so total is in [-1, 1]
    # Let's design each component to be in [-0.5, 0.5] or similar, or directly combine into [-1, 1].
    
    # Using negative exponential distances mapped to [-0.5, 0]
    r_ball_goal = 0.5 * (np.exp(-temp_goal * ball_to_goal_dist) * 2.0 - 1.0)  # range approx [-0.5, 0.5]
    r_ee_ball = 0.5 * (np.exp(-temp_ee * ee_to_ball_dist) * 2.0 - 1.0)        # range approx [-0.5, 0.5]

    # Let's use a simpler formulation that guarantees strict bounds and smooth gradients:
    # r_ball_goal in [-0.7, 0.3], r_ee_ball in [-0.3, 0.3], etc., ensuring sum is in [-1, 1].
    
    # Component 1: Ball to goal distance reward (higher weight since it's the main task)
    # Mapping distance [0, inf) to [-0.7, 0.3] roughly, using tanh or exp
    r_goal_comp = 1.0 / (1.0 + temp_goal * ball_to_goal_dist) - 0.5  # range in (-0.5, 0.5)
    r_goal_comp *= 1.4  # range in approx (-0.7, 0.7)
    
    # Component 2: End-effector to ball distance reward
    r_ee_comp = 1.0 / (1.0 + temp_ee * ee_to_ball_dist) - 0.5     # range in (-0.5, 0.5)
    r_ee_comp *= 0.6    # range in approx (-0.3, 0.3)

    # To strictly enforce sum in [-1, 1], let's clip or use bounded functions directly:
    # Let's define:
    r1 = 0.7 * (np.exp(-temp_goal * ball_to_goal_dist)) - 0.35  # range [-0.35, 0.35]
    r2 = 0.3 * (np.exp(-temp_ee * ee_to_ball_dist)) - 0.15     # range [-0.15, 0.15]
    
    # Let's use a normalized formulation:
    # Total reward = exp(-temp_goal * ball_to_goal_dist) * exp(-temp_ee * ee_to_ball_dist) mapped to [-1, 1]
    # But additive components are requested to be returned in a dictionary and sum to total.
    
    # Let's define components directly bounded:
    # Component 1: Goal reaching (weight 0.7)
    comp1 = 0.7 * np.tanh(1.0 / (1.0 + ball_to_goal_dist)) - 0.35 # strictly bounded
    # Let's use simple exponential mapping for smooth gradients:
    r_ball = 0.7 * np.exp(-temp_goal * ball_to_goal_dist) - 0.35
    r_ee = 0.3 * np.exp(-temp_ee * ee_to_ball_dist) - 0.15

    # Total reward is the sum
    total_reward = r_ball + r_ee

    # Ensure total reward is strictly clipped to [-1, 1] (though mathematically within bounds already)
    total_reward = np.clip(total_reward, -1.0, 1.0)

    individual_rewards = {
        "ball_to_goal": r_ball,
        "ee_to_ball": r_ee,
    }

    return total_reward, individual_rewards
