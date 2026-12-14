import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function to move the ball into the goal with the robot end-effector.
    
    Analysis of previous feedback:
    - Task scores reached 1.0 occasionally (Mean: 0.66), indicating the agent can solve the task, but needs better shaping and alignment.
    - The previous individual component values were unconstrained sum over episodes (e.g., ball_to_goal component values ~100-290), violating the strict [-1, 1] bounds per step.
    - Total reward must strictly be within [-1, 1] at every step, and the sum of individual components must equal the total reward.
    """

    # Extract positions
    end_effector_pos = observation[0:3]
    ball_pos = observation[4:7]

    # Distances
    ball_to_goal_dist = np.linalg.norm(ball_pos - target_pos)
    ee_to_ball_dist = np.linalg.norm(end_effector_pos - ball_pos)

    # Temperature parameters for exponential shaping
    temp_goal = 2.0
    temp_ee = 5.0

    # Components bounded in [-0.5, 0] each so their sum is in [-1, 0]
    # Alternatively, scale them to properly distribute the [-1, 1] range.
    # Let's design shaping:
    # 1. Reaching the ball with the end-effector
    r_ee_ball = -np.tanh(temp_ee * ee_to_ball_dist)  # range approx (-1, 0]
    
    # 2. Pushing the ball to the goal
    r_ball_goal = -np.tanh(temp_goal * ball_to_goal_dist)  # range approx (-1, 0]

    # Weighting the components
    w_ee = 0.3
    w_goal = 0.7

    # Total reward mapped to [-1, 1]
    # Since r_ee_ball and r_ball_goal are in [-1, 0], their weighted sum is in [-1, 0].
    # We can shift and scale to span [-1, 1] or directly allocate ranges.
    # Let's make individual components sum directly to a reward in [-1, 1]:
    
    # Let r_ee component contribute up to 0.4, r_goal component up to 0.6 (sum up to 1.0, minimum -1.0)
    # Using exponential terms mapped nicely:
    comp_ee = 0.4 * (np.exp(-temp_ee * ee_to_ball_dist) - 0.5) * 2  # range [-0.4, 0.4]
    comp_goal = 0.6 * (np.exp(-temp_goal * ball_to_goal_dist) - 0.5) * 2  # range [-0.6, 0.6]

    total_reward = comp_ee + comp_goal  # Strictly in [-1, 1]

    individual_rewards = {
        "ee_to_ball": comp_ee,
        "ball_to_goal": comp_goal
    }

    return total_reward, individual_rewards
