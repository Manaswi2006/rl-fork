import numpy as np
import numpy as np


def policy(observation, target_pos):
    eef_pos = observation[:3]
    peg_pos = observation[4:7]

    action = np.zeros(4)

    # Phase 1: Peg is on the table (not yet grasped and lifted)
    if peg_pos[2] < 0.05:
        xy_dist = np.linalg.norm(eef_pos[:2] - peg_pos[:2])
        z_diff = eef_pos[2] - peg_pos[2]

        if xy_dist > 0.02:
            # Lift up first if too low to avoid hitting the peg
            if eef_pos[2] < peg_pos[2] + 0.05:
                action = np.array([0.0, 0.0, 1.0, -1.0])
            else:
                # Hover above the grasp position
                target_eef = np.array([peg_pos[0], peg_pos[1], peg_pos[2] + 0.08])
                action[:3] = np.clip(40.0 * (target_eef - eef_pos), -1.0, 1.0)
                action[3] = -1.0
        elif z_diff > 0.005:
            # Descend straight onto the peg grasp site
            target_eef = np.array([peg_pos[0], peg_pos[1], peg_pos[2]])
            action[:3] = np.clip(40.0 * (target_eef - eef_pos), -1.0, 1.0)
            action[3] = -1.0
        else:
            # At grasp site: close gripper and begin gentle lift
            action[:2] = np.clip(40.0 * (peg_pos[:2] - eef_pos[:2]), -1.0, 1.0)
            action[2] = 0.2
            action[3] = 1.0

    # Phase 2: Peg is lifted, align with the hole and insert
    else:
        peg_head = peg_pos + np.array([-0.12, 0.0, 0.0])

        # If outside the hole and not yet aligned in Y/Z, stay in front of the hole entrance
        if peg_head[0] > target_pos[0] + 0.04 and (
            abs(peg_head[1] - target_pos[1]) > 0.008
            or abs(peg_head[2] - target_pos[2]) > 0.008
        ):
            desired_peg_head = np.array(
                [target_pos[0] + 0.05, target_pos[1], target_pos[2]]
            )
        else:
            # Aligned: push the peg head deep into the hole
            desired_peg_head = np.array(
                [target_pos[0] - 0.05, target_pos[1], target_pos[2]]
            )

        error = desired_peg_head - peg_head
        action[:3] = np.clip(40.0 * error, -1.0, 1.0)
        action[3] = 1.0

    return action
