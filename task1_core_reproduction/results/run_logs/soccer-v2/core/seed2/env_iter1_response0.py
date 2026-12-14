import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function to move the ball into the goal with the robot end-effector.
    
    Analysis of previous policy feedback:
    - Task scores: Max 1.0, Mean 0.66, which shows the agent is sometimes succeeding, but can be improved.
    - Component magnitudes: The previous component values summed to large numbers (e.g. over 100 per episode),
      violating the strict requirement that total reward and individual components must be constrained within [-1, 1] 
      and sum up properly per timestep.
    - We will restructure the reward to be strictly bounded per-timestep in [-1, 1], combining shaping 
      terms for reaching the ball and pushing the ball to the goal.
    """

    # Extract positions
    end_effector_pos = observation[0:3]
    ball_pos = observation[4:7]

    # Compute distances
    ee_to_ball_dist = np.linalg.norm(end_effector_pos - ball_pos)
    ball_to_goal_dist = np.linalg.norm(ball_pos - target_pos)

    # Temperature parameters for exponential shaping
    temp_ee = 4.0
    temp_goal = 2.0

    # Per-step bounded rewards in [0, 1]
    # Reaching the ball: closer end-effector to ball gives higher reward
    r_ee_ball = np.exp(-temp_ee * ee_to_ball_dist)
    
    # Moving ball to goal: closer ball to goal gives higher reward
    r_ball_goal = np.exp(-temp_goal * ball_to_goal_dist)

    # Combine into a single per-step reward, weighting ball-to-goal higher
    w_goal = 0.7
    w_ee = 0.3

    # Total reward mapped to [-1, 1]
    # Since r_ee_ball and r_ball_goal are in [0, 1], their weighted sum is in [0, 1].
    # We map this linearly to [-1, 1] via: 2 * (weighted_sum) - 1
    weighted_sum = w_goal * r_ball_goal + w_ee * r_ee_ball
    total_reward = 2.0 * weighted_sum - 1.0

    # Individual components must sum up to total_reward
    # We allocate the same linear transformation to individual components
    component_goal = 2.0 * (w_goal * r_ball_goal) - (w_goal) # splits the -1 offset proportionally
    component_ee = 2.0 * (w_ee * r_ee_ball) - (w_ee)

    individual_rewards = {
        "ball_to_goal": component_goal,
        "ee_to_ball": component_ee,
    }

    return total_reward, individual_rewards
