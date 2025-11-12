import numpy as np
from scipy.linalg import block_diag

def generate_transition_probabilities(NUM_DAMAGE_STATES):
    """
    Generates transition probabilities for a machine.
    Ensures probabilities are ordered decreasingly and sum to 1.
    """
    probs = np.sort(np.random.uniform(0, 1, NUM_DAMAGE_STATES - 1))[::-1]
    return np.column_stack((probs, 1 - probs))  # Two probabilities per state

def initialize_transition_matrices(NUM_MACHINES, NUM_DAMAGE_STATES, HOMOGENEOUS=True):
    """
    Creates transition matrices P0 (no repair) and P1 (with repair) for all machines.
    If HOMOGENEOUS=True, all machines share identical transition matrices.
    """
    P0_all = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES, NUM_DAMAGE_STATES))
    P1_all = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES, NUM_DAMAGE_STATES))

    if HOMOGENEOUS:
        print('HOMOGENEOUS')
        # Generate one set of transitions for all machines
        transitions = generate_transition_probabilities(NUM_DAMAGE_STATES)

        for i in range(NUM_DAMAGE_STATES - 1):
            P0_all[:, i, i + 1] = transitions[i, 0]
            P0_all[:, i, 0] = transitions[i, 1]

        P0_all[:, -1, 0] = 1
        P1_all[:, :, 0] = 1

    else:
        print("HETEROGENEOUS")
        # Each machine has its own transition probabilities
        for m in range(NUM_MACHINES):
            transitions = generate_transition_probabilities(NUM_DAMAGE_STATES)

            for i in range(NUM_DAMAGE_STATES - 1):
                P0_all[m, i, i + 1] = transitions[i, 0]
                P0_all[m, i, 0] = transitions[i, 1]

            P0_all[m, -1, 0] = 1
            P1_all[m, :, 0] = 1
    
    return P0_all, P1_all

def initialize_reward_matrices(P0_all, D, a, NUM_MACHINES, NUM_DAMAGE_STATES, HOMOGENEOUS=True, positive=True, eps=1e-6):
    """
    Initializes reward matrices R0 (passive) and R1 (repair).
    If HOMOGENEOUS=True, all machines share the same cost parameters (Cm, Km).
    """
    R0_all = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES))
    R1_all = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES))

    if HOMOGENEOUS:
        print("HOMOGENEOUS")
        Cm = np.random.uniform(D, D + 25)
        Km = a * Cm

        for k in range(NUM_DAMAGE_STATES):
            R0_all[:, k] = P0_all[:, k, 0] * (-Km)

        R1_all[:, :] = -Cm

    else:
        print("HETEROGENEOUS")
        for m in range(NUM_MACHINES):
            Cm = np.random.uniform(D, D + 25)
            Km = a * Cm

            for k in range(NUM_DAMAGE_STATES):
                R0_all[m, k] = P0_all[m, k, 0] * (-Km)

            R1_all[m, :] = -Cm

    if positive:
        min_val = min(R0_all.min(), R1_all.min())
        R0_all = R0_all - min_val + eps
        R1_all = R1_all - min_val + eps

    #print(f"R0.shape = {R0_all.shape}")
    return R0_all, R1_all

def flattenend_matrix(matrix):
    if len(matrix.shape) == 3:
        matrix = block_diag(*matrix)
    elif len(matrix.shape) == 2:
        matrix = matrix.flatten()

    return matrix