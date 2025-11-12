from Linear_Program import linear_program
from transition_matrices import *
from dynamic_programming_rewards import compute_dp_reward, compute_optimal_and_lp_cost
from simulation import simulate_rewards, simulate_greedy_damage_policy
from whittle_index_calculation import whittle_indices

import matplotlib.pyplot as plt

NUM_MACHINES= 3
NUM_DAMAGE_STATES = 8
discount = 0.95
discounted = True
time_horizon = 1000
num_samples = 10

D_values = [0, 10, 20, 25, 30, 35, 40, 50]  #
a_values = [1.5, 2.0, 3.0, 4.0, 5.0] #

def calculate_avg_cost_score():

    lp_scores = []
    #whittle_scores = []
    greedy_scores = []

    for D in D_values:
        for a in a_values:
            print(f"-------------------------Calculating for D = {D}, a = {a}---------------------------------")
            for _ in range(num_samples):
                lp_score = []
                #whittle_score = []
                greedy_score = []

                for __ in range(num_samples):
                    w_indices = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES))
                    P0, P1 = initialize_transition_matrices(NUM_MACHINES = 3, NUM_DAMAGE_STATES = NUM_DAMAGE_STATES, HOMOGENEOUS=False)
                    R0, R1 = initialize_reward_matrices(P0, D = D, a = a, NUM_MACHINES=3, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, HOMOGENEOUS=False)
                    #opt_rewards, lp_rewards = compute_optimal_and_lp_cost(10, 1.5, P0, P1, R0, R1,discounted_prob=discounted,  max_iterations=500, gamma=discount,
                    #                                                      NUM_MACHINES=NUM_MACHINES, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES)
                    #lp_rewards = compute_dp_reward(P0, P1, R0, R1, policy = "lp", discount = None, time_horizon = 1000)
                    lp_ordering, lp_indices_max, opt_prob = linear_program(P0, P1, R0, R1, alpha=0.333, NUM_MACHINES=3, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, discount = discount, min_prob = False)
                    lp_ordering, lp_indices, opt_min = linear_program(P0, P1, R0, R1, alpha=0.333, NUM_MACHINES = 3, NUM_DAMAGE_STATES = NUM_DAMAGE_STATES, discount = discount, min_prob = True)
                    lp_indices_max = np.reshape(lp_indices, (NUM_MACHINES, NUM_DAMAGE_STATES))
                    lp_rewards, lp_traj = simulate_rewards(P0, P1, R0, R1, lp_indices_max, NUM_MACHINES=NUM_MACHINES, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, discount=discount,
                                                        discounted=discounted, time_horizon=time_horizon)
                    for m in range(NUM_MACHINES):
                        w_ordering, w_indices[m] = whittle_indices(P0[m], P1[m], R0[m], R1[m], discount_factor=discount)
                    #whittle_rewards, whittle_traj = simulate_rewards(P0, P1, R0, R1, indices=w_indices, NUM_MACHINES=NUM_MACHINES,
                    #                                    NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, discount=discount, discounted=discounted, time_horizon=time_horizon)
                    greedy_rewards, greedy_traj = simulate_greedy_damage_policy(P0, P1, R0, R1, NUM_MACHINES=NUM_MACHINES,
                                                                                NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, time_horizon=time_horizon)
                    # if discounted:
                    #     print("DISCOUNTED RESULTS")
                    #     print(f"Optimal min value = {opt_min/(1 - discount)*NUM_MACHINES}")
                    #     #print(f"DP rewards = {opt_rewards}")
                    #     print(f"LP Rewards = {lp_rewards}")
                    #     print(f"Optimal max value = {opt_prob/(1 - discount)*NUM_MACHINES}")

                    lp_policy_reward = lp_rewards/time_horizon/NUM_MACHINES
                    #whittle_policy_reward = whittle_rewards/time_horizon/NUM_MACHINES
                    greedy_policy_rewards = greedy_rewards/time_horizon/NUM_MACHINES
                    print("AVERAGE COST RESULTS")
                    print(f"LP Min value = {opt_min}")
                    #print(f"Optimal Policy Rewards = {opt_rewards}")
                    print(f"LP Index Policy Rewards = {lp_rewards/time_horizon/NUM_MACHINES}")
                    #print(f"Whittle Index Policy Rewards = {whittle_policy_reward}")
                    print(f"Greedy Policy Rewards = {greedy_policy_rewards}")
                    print(f"LP Max value = {opt_prob}")
                    lp_score.append((lp_policy_reward - opt_min)/(opt_prob - opt_min))
                    greedy_score.append((greedy_policy_rewards - opt_min)/ (opt_prob - opt_min))
                    #whittle_score.append((whittle_policy_reward - opt_min)/(opt_prob - opt_min))

                lp_scores.append(np.mean(lp_score))
                greedy_scores.append(np.mean(greedy_score))
                #whittle_scores.append(np.mean(whittle_score))

    return lp_scores, greedy_scores

if __name__ == "__main__":
    #lp_scores, whittle_scores = calculate_avg_cost_score()  # your function
    if discount is None:
        lp_scores, greedy_scores = calculate_avg_cost_score()  # your function
        # Use simple indices as x values
        y = lp_scores
        x = greedy_scores

        plt.figure(figsize=(8, 5))
        plt.scatter(x, y, color='blue', s=60, label='Score Points')

        plt.xlabel("Greedy Policy Score")
        plt.ylabel("LP Index Policy Score")
        plt.title("Comparison of LP Index policy with Greedy Policy using score function")
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend()
        plt.savefig("score_function_avg_cost_lp_greedy.png", dpi=300, bbox_inches='tight')
        plt.show()    
    
    else:
        P0, P1 = initialize_transition_matrices(NUM_MACHINES = 3, NUM_DAMAGE_STATES = NUM_DAMAGE_STATES, HOMOGENEOUS=False)
        R0, R1 = initialize_reward_matrices(P0, D = 0, a = 1.5, NUM_MACHINES=3, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, HOMOGENEOUS=False)
        opt_rewards, lp_rewards = compute_optimal_and_lp_cost(0, 1.5, P0, P1, R0, R1,discounted_prob=discounted,  max_iterations=time_horizon, gamma=discount,
                                                              NUM_MACHINES=NUM_MACHINES, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES)
        
        #lp_rewards = compute_dp_reward(P0, P1, R0, R1, policy = "lp", discount = None, time_horizon = 1000)
        lp_ordering, lp_indices_max, opt_prob = linear_program(P0, P1, R0, R1, alpha=0.333, NUM_MACHINES=3, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, discount = discount, min_prob = False)
        lp_ordering, lp_indices, opt_min = linear_program(P0, P1, R0, R1, alpha=0.333, NUM_MACHINES = 3, NUM_DAMAGE_STATES = NUM_DAMAGE_STATES, discount = discount, min_prob = True)
        lp_indices_max = np.reshape(lp_indices, (NUM_MACHINES, NUM_DAMAGE_STATES))
        lp_rewards_simulated, lp_traj = simulate_rewards(P0, P1, R0, R1, lp_indices_max, NUM_MACHINES=NUM_MACHINES, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, discount=discount,
                                                        discounted=discounted, time_horizon=time_horizon)
        print("DISCOUNTED RESULTS")
        print(f"LP min value = {opt_min/(1 - discount)*NUM_MACHINES}")
        print(f"Optimal Policy rewards = {opt_rewards}")
        print(f"LP Index Policy Rewards = {lp_rewards}")
        print(f"LP Index Policy simulated rewards = {lp_rewards_simulated}")
        print(f"LP max value = {opt_prob/(1 - discount)*NUM_MACHINES}")