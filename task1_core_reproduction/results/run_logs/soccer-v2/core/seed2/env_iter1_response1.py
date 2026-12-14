import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function to move the ball into the goal with the robot end-effector.
    
    Analysis of previous feedback:
    - Task scores were sometimes 1.0, showing the task is learnable, but average was 0.66.
    - The reward components had very large magnitudes (accumulated over episode steps), indicating we need per-step bounded rewards to stay strictly in [-1, 1].
    - We need to combine reaching the ball and pushing the ball to the goal in a tightly shaped, smooth per-step reward.
    """

    # Extract positions
    end_effector_pos = observation[0:3]
    ball_pos = observation[4:7]

    # Distances
    ee_to_ball_dist = np.linalg.norm(end_effector_pos - ball_pos)
    ball_to_goal_dist = np.linalg.norm(ball_pos - target_pos)

    # Temperature parameters for exponential shaping
    temp_ee = 5.0
    temp_goal = 2.0

    # Per-step shaping components, each bounded in [0, 1]
    # Reaching reward: close to 1 when end-effector is touching the ball
    r_reach = np.exp(-temp_ee * ee_to_ball_dist)
    
    # Pushing reward: close to 1 when ball is at the goal
    r_push = np.exp(-temp_goal * ball_to_goal_dist)

    # Weighted combination to form per-step reward in [0, 1]
    w_reach = 0.3
    w_push = 0.7
    
    r_step_positive = w_reach * r_reach + w_push * r_push  # range [0, 1]

    # Map to [-1, 1] to satisfy the exact requirement
    reward = 2.0 * r_step_positive - 1.0

    # Individual components scaled consistently to sum up to total reward
    individual_rewards = {
        "reach": 2.0 * (w_reach * r_reach) - (w_reach),
        "push": 2.0 * (w_push * r_push) - (w_push),
    }

    return reward, individual_rewards
