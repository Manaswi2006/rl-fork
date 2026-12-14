import numpy as np
def reward_function(observation, action, target_pos):
    """
    Improved reward function to move the ball into the goal with the robot end-effector.

    observation: np.array of shape (11,)
        [end_effector_x, end_effector_y, end_effector_z,
         gripper_open, 
         ball_x, ball_y, ball_z,
         ball_quat_w, ball_quat_x, ball_quat_y, ball_quat_z]
    action: np.array of shape (4,)
        [delta_x, delta_y, delta_z, gripper_torque]
    target_pos: np.array of shape (3,)
        Target xyz position of the ball (goal position)
    """

    # Extract positions
    end_effector_pos = observation[0:3]
    ball_pos = observation[4:7]

    # Distances
    ball_to_goal_dist = np.linalg.norm(ball_pos - target_pos)
    ee_to_ball_dist = np.linalg.norm(end_effector_pos - ball_pos)

    # Temperature parameters
    temp_ball_goal = 2.0
    temp_ee_ball = 5.0

    # Exponential reward components bounded in [0, 1]
    # When ball reaches the goal, r_ball_goal -> 1.0
    # When EE reaches the ball, r_ee_ball -> 1.0
    r_ball_goal = np.exp(-temp_ball_goal * ball_to_goal_dist)
    r_ee_ball = np.exp(-temp_ee_ball * ee_to_ball_dist)

    # Weights to combine the components
    w_ball_goal = 0.8
    w_ee_ball = 0.2

    # Weighted sum bounded in [0, 1]
    total_unscaled = w_ball_goal * r_ball_goal + w_ee_ball * r_ee_ball

    # Map from [0, 1] to [-1, 1] to strictly adhere to the reward constraints
    reward = 2.0 * total_unscaled - 1.0

    # Individual components mapped consistently to sum up to the total reward
    # reward = (2 * w_ball_goal * r_ball_goal - w_ball_goal) + (2 * w_ee_ball * r_ee_ball - w_ee_ball)
    # Sum of these components equals 2 * total_unscaled - 1 = reward.
    comp_ball_goal = 2.0 * w_ball_goal * r_ball_goal - w_ball_goal
    comp_ee_ball = 2.0 * w_ee_ball * r_ee_ball - w_ee_ball

    individual_rewards = {
        "ball_to_goal": comp_ball_goal,
        "ee_to_ball": comp_ee_ball,
    }

    return reward, individual_rewards
