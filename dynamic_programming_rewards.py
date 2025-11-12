import numpy as np

from transition_matrices import flattenend_matrix
from Linear_Program import linear_program

def generate_machine_states(NUM_MACHINES=3, NUM_DAMAGE_STATES=8):
    
    grid = np.meshgrid(*[range(NUM_DAMAGE_STATES)] * NUM_MACHINES)
    states = np.vstack([g.flatten() for g in grid]).T
    return states

def compute_optimal_and_lp_cost(D, a, P0_all, P1_all, R0_all, R1_all, NUM_DAMAGE_STATES = 8, NUM_MACHINES = 3, discounted_prob = False, max_iterations=1000, gamma=0.95, tol=1e-6):
    """
    This code will output a vector of size 512
    """
    """Computes the optimal cost using Value Iteration."""
    all_machine_states = generate_machine_states(NUM_MACHINES=NUM_MACHINES, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES)
    state_to_index = {tuple(state): idx for idx, state in enumerate(all_machine_states)}
    num_states = len(all_machine_states)
    V = np.zeros(num_states) # V opt
    V_lp = np.zeros(num_states) ## ADDITION 1 

    """
    Initialize whittle indices and define 'whittle_action_profile'
    """
    if discounted_prob:
        print("In discounted VI")
        lp_ordering, lp_indices, opt_val = linear_program(P0_all, P1_all, R0_all, R1_all, alpha = 0.333, 
                                                          discount=gamma, NUM_MACHINES=NUM_MACHINES, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES)
        lp_indices = np.reshape(lp_indices, (NUM_MACHINES, NUM_DAMAGE_STATES))
        print(f"lp indices = {lp_indices}")

        for iteration in range(max_iterations):
            V_old = V.copy()
            V_lp_old = V_lp.copy()
            max_diff = 0

            if iteration % 10 == 0:
                print(f"Iteration {iteration}: max(V)={np.max(V)}, min(V)={np.min(V)}")

            for s, state in enumerate(all_machine_states):
                m1, m2, m3 = state  # Extract machine states
                machine_indices = [lp_indices[m][state[m]] for m in range(NUM_MACHINES)]
                reward_of_all_actions = []
                selected_machine = int(np.argmax(machine_indices)) if np.max(machine_indices) > 0 else None
                ###
                lp_action_profile = [0,0,0] if selected_machine is None else [1 if m == selected_machine else 0 for m in range(NUM_MACHINES)]
                ###

                # Compute cost when active
                for activation_profile in [[0,0,0], [1,0,0], [0,1,0], [0,0,1]]:
                    """compute the cost of activing the arms in "activation profile"""
                    R = [R0_all[arm, state[arm]] if activation_profile[arm] == 0 else R1_all[arm, state[arm]] for arm in [0,1,2]]
                    P = [P0_all[arm, state[arm]] if activation_profile[arm] == 0 else P1_all[arm, state[arm]] for arm in [0,1,2]]

                    value_sum_active = 0
                    value_lp = 0
                    
                    for next_s1 in range(NUM_DAMAGE_STATES):
                        for next_s2 in range(NUM_DAMAGE_STATES):
                            for next_s3 in range(NUM_DAMAGE_STATES):
                                next_state_index = state_to_index[(next_s1, next_s2, next_s3)]
                                value_sum_active += (
                                    P[0][next_s1] * P[1][next_s2] * P[2][next_s3] * V_old[next_state_index]
                                )
                                value_lp += P[0][next_s1] * P[1][next_s2] * P[2][next_s3] * V_lp_old[next_state_index]
                    
                    reward_of_all_actions.append(sum(R) + gamma * value_sum_active)

                    if activation_profile == lp_action_profile:
                        V_lp[s] = sum(R) + gamma * value_lp

                # Bellman update
                V[s] = max(reward_of_all_actions)
                max_diff = max(max_diff, abs(V[s] - V_old[s])) + np.max(np.abs(max_diff, abs(V_lp - V_lp_old)))
    
            if max_diff < tol:
                print(f"Converged after {iteration + 1} iterations.")
                break

        return V[0], V_lp[0]


    else:
        print("In average cost VI")
        lp_ordering, lp_indices, opt_val = linear_program(P0=P0_all, P1 = P1_all, R0 = R0_all, R1 = R1_all, alpha=1/NUM_MACHINES, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, discount=gamma)
        lp_indices = np.reshape(lp_indices, (NUM_MACHINES, NUM_DAMAGE_STATES))
        print(f"lp indices = {lp_indices}")
        
        g = 0.0
        g_lp = 0.0 

        for iteration in range(max_iterations):
            V_old = V.copy()
            V_lp_old = V_lp.copy()
            max_diff = 0

            if iteration % 10 == 0:
                print(f"Iteration {iteration}: max(V)={np.max(V)}, min(V)={np.min(V)}")
            
            td_errors = []
            td_errors_lp = []

            for s, state in enumerate(all_machine_states):
                m1, m2, m3 = state  # Extract machine states

                rewards_of_all_actions = []

                ###
                machine_indices = [lp_indices[m][state[m]] for m in range(NUM_MACHINES)]
                selected_machine = np.argmax(machine_indices) if np.max(machine_indices) > 0 else None
                lp_action_profile = [0,0,0] if selected_machine is None else [1 if m == selected_machine else 0 for m in range(NUM_MACHINES)]
                # if iteration % 10 == 0:
                #     print(f"machine indices = {machine_indices}")
                #     print(f"selected machine = {selected_machine}")
                #     print(f"lp action profile  = {lp_action_profile}")
                ###

                # Compute cost when active
                for activation_profile in [[0,0,0], [1,0,0], [0,1,0], [0,0,1]]:
                    """compute the cost of activating the arms in "activation profile"""
                    # R will be a list of 3 elements for each of the three machines according to the action taken on them
                    # P will be a 3x8 matrix according to the state of each machine

                    R = [R0_all[arm, state[arm]] if activation_profile[arm] == 0 else R1_all[arm, state[arm]] for arm in [0,1,2]]
                    P = [P0_all[arm, state[arm]] if activation_profile[arm] == 0 else P1_all[arm, state[arm]] for arm in [0,1,2]]
                    
                    #   print(f"R.shape = {np.asarray(R).shape}")
                    #   print(f"P.shape = {np.asarray(P).shape}")

                    value_sum_active = 0
                    value_lp = 0
                    
                    for next_s1 in range(NUM_DAMAGE_STATES):
                        for next_s2 in range(NUM_DAMAGE_STATES):
                            for next_s3 in range(NUM_DAMAGE_STATES):
                                next_state_index = state_to_index[(next_s1, next_s2, next_s3)]
                                
                                #   print(f"P[0][next_s1] = {P[0][next_s1]}")
                                #   print(f"P[1][next_s2] = {P[1][next_s2]}")
                                #   print(f'P[2][next_s3] = {P[2][next_s3]}')
                                #   print(f"V_old[next_state_index = {V_old[next_state_index]}")

                                value_sum_active += (
                                    P[0][next_s1] * P[1][next_s2] * P[2][next_s3] * V_old[next_state_index]
                                )
                                value_lp += P[0][next_s1] * P[1][next_s2] * P[2][next_s3] * V_lp_old[next_state_index]
                    
                    rewards_of_all_actions.append(sum(R) - g + value_sum_active)
                    
                    td_error = sum(R) + value_sum_active - V[s]
                    td_errors.append(td_error)

                    if activation_profile == lp_action_profile:
                        V_lp[s] = sum(R) - g_lp + value_lp

                        # --- compute TD error for this state (for g estimation) ---
                        td_error_lp = sum(R) + value_lp - V_lp_old[s]
                        td_errors_lp.append(td_error_lp)

                    # Bellman update
                V[s] = max(rewards_of_all_actions)
                max_diff = max(max_diff, abs(V[s] - V_old[s])) + max(max_diff, np.max(np.abs(V_lp-V_lp_old)))
                
                g = np.mean(td_errors)
                g_lp = np.mean(td_errors_lp)

                V_lp -= V_lp[0]
                V -= V[0]

            if max_diff < tol:
                print(f"Converged after {iteration + 1} iterations.")
                break

        return g, g_lp  # Return mean optimal cost over all states


def compute_dp_reward(P0, P1, R0, R1, policy = "lp", discount = None, NUM_MACHINES=3, NUM_DAMAGE_STATES = 8, time_horizon = 1000):
    
    all_possible_states = generate_machine_states()
    num_states = len(all_possible_states)
    num_actions = 4
    P = np.zeros((num_states, num_actions, num_states))
    R = np.zeros((num_states, num_actions))

    V_new = np.zeros(num_states)
    V_old = np.zeros(num_states)
    V_prev = np.zeros(num_states)

    if policy == "optimal":
        print("Inside DP rewards for optimal policy")
        for s, state in enumerate(all_possible_states):
            for a, action in enumerate([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]):
                R[s,a] = np.sum([R0[m, state[m]] if action[m] == 0 else R1[m, state[m]] for m in range(len(state))])
                for next_s, next_state in enumerate(all_possible_states):
                    P[s, a, next_s] = np.prod([P0[m][state[m]][next_state[m]] if action[m] == 0 else P1[m][state[m]][next_state[m]] for m in range(len(state))])

        if discount is None:
            for iteration in range(time_horizon):
                Q = R + P @ V_old
                V_new = np.max(Q, axis=1)

                # Estimate average reward (gain)
                g = np.mean(V_new[0] - V_old[0])

                # Normalize relative values (fix one state’s value = 0)
                V_new -= V_new[0]

                delta = np.max(np.abs(V_new - V_old))

                if iteration % 5 == 0:
                    print(f"Iteration = {iteration}, V = {V_new[1]}, g = {g:.4f}, delta = {delta:.2e}")

                if delta < 1e-8:
                    print(f"Converged at iteration {iteration}, average reward g = {g:.6f}")
                    break

                V_old = V_new.copy()

            r = g
            return r
        
        else:
            for iteration in range(time_horizon):
                Q = R + discount*P @ V_old
                V_new = np.max(Q, axis=1)

                delta = np.max(np.abs(V_new - V_old))

                if iteration % 5 == 0:
                    print(f"Iteration = {iteration}, V = {V_new[1]}, g = {g:.4f}, delta = {delta:.2e}")

                if delta < 1e-8:
                    print(f"Converged at iteration {iteration}, delta = {delta}")
                    break

                V_old = V_new.copy()

            return V_new[0]

# use membership test (fix boolean bug)
    elif policy in ("lp", "whittle"):
        # --- Build heuristic transition & reward matrices ---
        P_heuristic = np.zeros((num_states, num_states))
        R_heuristic = np.zeros((num_states))

        # ensure indices_all initialized
        indices_all = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES))

        if policy == "lp":
            P0_flat, P1_flat, R0_flat, R1_flat = flattenend_matrix(P0), flattenend_matrix(P1), flattenend_matrix(R0), flattenend_matrix(R1)
            ordering, indices, opt_val = linear_program(P0_flat, P1_flat, R0_flat, R1_flat, alpha = 1/NUM_MACHINES)
            indices_all = np.reshape(indices, (NUM_MACHINES, NUM_DAMAGE_STATES))
            print(f"LP Indices = {indices_all}")

        # Build heuristic policy from indices_all
        for s, state in enumerate(all_possible_states):
            machine_indices = [indices_all[m][state[m]] for m in range(NUM_MACHINES)]
            # choose machine with highest index (if strictly positive)
            if np.max(machine_indices) > 0:
                selected_machine = int(np.argmax(machine_indices))
                R_heuristic[s] = sum(R1[m, state[m]] if m == selected_machine else R0[m, state[m]] for m in range(NUM_MACHINES))
                # fill transition probabilities: product across machines
                probs = [P1[m][state[m]][next_state[m]] if m == selected_machine else P0[m][state[m]][next_state[m]] 
                        for m in range(NUM_MACHINES)]
                # we need to do this for each next_state
                for next_s, next_state in enumerate(all_possible_states):
                    P_heuristic[s, next_s] = np.prod([P1[m][state[m]][next_state[m]] if m == selected_machine else P0[m][state[m]][next_state[m]]
                                                    for m in range(NUM_MACHINES)])
            else:
                # no machine selected => all passive
                R_heuristic[s] = sum(R0[m, state[m]] for m in range(NUM_MACHINES))
                for next_s, next_state in enumerate(all_possible_states):
                    P_heuristic[s, next_s] = np.prod([P0[m][state[m]][next_state[m]] for m in range(NUM_MACHINES)])

        # --- Diagnostics ---
        print("R_heuristic mean per state =", np.mean(R_heuristic))
        print("R0 mean =", np.mean(R0), "R1 mean =", np.mean(R1))
        print("Diagnostics for LP heuristic:")
        print(" R_heuristic mean/min/max:", R_heuristic.mean(), R_heuristic.min(), R_heuristic.max())
        row_sums = P_heuristic.sum(axis=1)
        print(" P_heuristic row sum stats: mean, min, max:", row_sums.mean(), row_sums.min(), row_sums.max())

        # --- Method A: Relative Value Iteration (RVI) for average reward ---
        V_old = np.zeros(num_states)
        g_rvi = 0.0
        ref_state = 0
        
        for iteration in range(time_horizon):
            V_temp = R_heuristic + P_heuristic @ V_old
            # estimate gain as increment at reference state
            g_new = float(V_temp[ref_state] - V_old[ref_state])
            V_new = V_temp - V_temp[ref_state]  # normalize
            delta = np.max(np.abs(V_new - V_old))
            g_rvi = g_new

            if iteration % 20 == 0:
                print(f"RVI iter {iteration}: g = {g_rvi:.6f}, delta = {delta:.2e}")

            if delta < 1e-10:
                print(f"RVI converged at iter {iteration}, g = {g_rvi:.12f}")
                break
            V_old = V_new

        # --- Method B: stationary distribution -> direct average reward computation
        # If the chain is reducible, eigen computation might be tricky; handle gracefully.
        try:
            # transpose because we want left eigenvector of P (pi P = pi) -> eig of P^T
            evals, evecs = np.linalg.eig(P_heuristic.T)
            # find eigenvector corresponding to eigenvalue 1
            idx = np.argmin(np.abs(evals - 1.0))
            pi = np.real(evecs[:, idx])
            if np.all(np.isclose(pi, 0)):
                raise Exception("Eigenvector is zero")
            pi = np.abs(pi)
            pi = pi / np.sum(pi)
            g_stationary = float(np.dot(pi, R_heuristic))
            print("Stationary distribution average reward g_stationary =", g_stationary)
        except Exception as e:
            print("Stationary distribution method failed:", e)
            g_stationary = None

        print("RVI g:", g_rvi, "Stationary g:", g_stationary)
        # consistency check
        if g_stationary is not None and not np.isclose(g_stationary, g_rvi, rtol=1e-2, atol=1e-6):
            print("WARNING: RVI and stationary methods disagree (factor):", g_rvi, g_stationary)

        r = g_rvi if g_stationary is None else g_stationary  # prefer stationary if available
        return r



        
    else:
        print("The type of policy entered for evaluation is invalid!!")
    
    r = np.mean(V_new - V_prev)

    return r
    