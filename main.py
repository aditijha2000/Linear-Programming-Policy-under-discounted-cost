from Linear_Program import linear_program
from transition_matrices import *
from dynamic_programming_rewards import compute_dp_reward, compute_optimal_and_lp_cost
from simulation import simulate_rewards, simulate_greedy_damage_policy
from whittle_index_calculation import whittle_indices

import matplotlib.pyplot as plt
import os
import random 
from pprint import pprint
import sys
 
print("Reached after imports")

#sys.stdout = open("full_output_log.txt", "w")

#print("RUNNING FILE:", __file__)

#print("#############################################")

NUM_MACHINES= 3
NUM_DAMAGE_STATES = 8
time_horizon = 10000
num_samples = 5
num_episodes = 10
warmup_steps = 200

D_values = [0, 10, 20, 25, 30, 40, 50]  #
a_values = [1.5, 2.0, 3.0, 4.0, 5.0] # 

np.random.seed(42)
random.seed(42)
    
def confidence_interval(arr):
    arr = np.array(arr)
    std = np.std(arr, ddof=1)
    ci = 1.96 * std / np.sqrt(len(arr))
    return ci


def calculate_compare_rewards(discount_factor, num_samples=10, num_episodes=50):

    results = {}
    discounted = True if discount_factor is not None else False
    count_rewards = {}
    if discounted:
        print("================ DISCOUNTED COST ================")  
    else:
        print("================ AVERAGE COST ================")

    for D in D_values:
        for a in a_values:
            print(f"---- Running (D={D}, a={a}) ----")

            count = 0

            # Store sample-level results
            lp_samples = []
            whittle_samples = []
            greedy_samples = []

            opt_min_samples = []
            opt_max_samples = []

            # Transition/reward matrices fixed for all samples
            P0, P1 = initialize_transition_matrices(
                NUM_MACHINES=NUM_MACHINES,
                NUM_DAMAGE_STATES=NUM_DAMAGE_STATES,
                HOMOGENEOUS=True
            )

            R0, R1 = initialize_reward_matrices(
                P0, D=D, a=a,
                NUM_MACHINES=NUM_MACHINES,
                NUM_DAMAGE_STATES=NUM_DAMAGE_STATES,
                HOMOGENEOUS=True
            )

            # Whittle indices
            w_indices = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES))
            w_ordering = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES))
            for m in range(NUM_MACHINES):
                w_ordering[m], w_indices[m] = whittle_indices(P0[m], P1[m], R0[m], R1[m], discount_factor)

            # LP solve (max/min)
            _, lp_idx_max, opt_max = linear_program(P0, P1, R0, R1, alpha=0.333,
                                                    NUM_MACHINES=NUM_MACHINES, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES,
                                                    discount=discount_factor, min_prob=False)

            _, lp_idx_min, opt_min = linear_program(P0, P1, R0, R1, alpha=0.333,
                                                    NUM_MACHINES=NUM_MACHINES, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES,
                                                    discount=discount_factor, min_prob=True)

            # Adjust discounted LP values
            if discounted:
                opt_min = opt_min/(1 - discount_factor) * NUM_MACHINES
                opt_max = opt_max/(1 - discount_factor) * NUM_MACHINES

            lp_indices = lp_idx_max.reshape(NUM_MACHINES, NUM_DAMAGE_STATES)

            # ---- K SAMPLES LOOP ----
            for s in range(num_samples):
                print(f'---------------- Sample {s}--------------------')
                # NEW RANDOM SEED FOR EACH SAMPLE
                np.random.seed(1234 + s)
                random.seed(1234 + s)

                lp_ep_rewards = []
                whittle_ep_rewards = []
                greedy_ep_rewards = []

                # ---- E EPISODES FOR THIS SAMPLE ----
                for e in range(num_episodes):
                    print(f'-------------------- episode {e}-------------------------')
                    lp_reward, lp_traj = simulate_rewards(P0, P1, R0, R1, lp_indices, warmup_steps, NUM_MACHINES = 3,
                                     NUM_DAMAGE_STATES = 8, discounted = discounted, discount = discount_factor,
                                       time_horizon = time_horizon)

                    whittle_reward, whittle_traj = simulate_rewards(P0, P1, R0, R1, w_indices, warmup_steps,
                         NUM_MACHINES = 3, NUM_DAMAGE_STATES = 8, discounted = discounted, 
                         discount = discount_factor, time_horizon = time_horizon)

                    greedy_reward, greedy_traj = simulate_greedy_damage_policy(P0, P1, R0, R1, NUM_MACHINES=NUM_MACHINES,
                                             NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, warmup_steps=warmup_steps, 
                                  time_horizon=time_horizon, discount=discount_factor, discounted=discounted)

                    if lp_reward < greedy_reward:
                        count += 1

                    # Normalize for average-cost
                    if not discounted:
                        lp_reward /= ((time_horizon - warmup_steps) * NUM_MACHINES)
                        whittle_reward /= ((time_horizon - warmup_steps) * NUM_MACHINES)
                        greedy_reward /= ((time_horizon - warmup_steps) * NUM_MACHINES)

                    print(f"LP Problem minimum value = {opt_min}")
                    print(f"LP Policy Rewards = {lp_reward}")
                    print(f"Whittle Policy Rewards = {whittle_reward}")
                    print(f"Greedy Policy Rewards = {greedy_reward}")
                    print(f"LP Problem maximum value = {opt_max}")

                    lp_ep_rewards.append(lp_reward)
                    whittle_ep_rewards.append(whittle_reward)
                    greedy_ep_rewards.append(greedy_reward)

                # Done E episodes → SAMPLE MEAN
                lp_samples.append(np.mean(lp_ep_rewards))
                whittle_samples.append(np.mean(whittle_ep_rewards))
                greedy_samples.append(np.mean(greedy_ep_rewards))

                opt_min_samples.append(opt_min)
                opt_max_samples.append(opt_max)

            count_rewards[(D,a)] = count

            # Store sample-level results for this (D,a)
            results[(D, a)] = {
                "lp": lp_samples,
                "whittle": whittle_samples,
                "greedy": greedy_samples,
                "opt_min": opt_min_samples,
                "opt_max": opt_max_samples,
            }
    print("---------------Results Dictionary-----------------")
    pprint(results)

    print("---------------Counts Dictionary-----------------")
    pprint(count_rewards)

    filename = "rewards_dict_discounted.npy" if discounted else "rewards_dict_average.npy"
    np.save(filename, results, allow_pickle=True)
    return results

def compare_lp_vs(policy_name, score_dict, cost_criterion):

    plt.figure(figsize=(9, 7))

    for (D, a), poldata in score_dict.items():

        # ---------------------------
        # 1. Extract values
        # ---------------------------
        x_samples = poldata[policy_name]["scores"]
        y_samples = poldata["lp"]["scores"]

        x_mean = poldata[policy_name]["mean"]
        y_mean = poldata["lp"]["mean"]

        x_low, x_high = poldata[policy_name]["CI"]
        y_low, y_high = poldata["lp"]["CI"]

        # ---------------------------
        # 2. Plot all samples
        # ---------------------------
        plt.scatter(
            x_samples, 
            y_samples, 
            s=20, 
            color="gray", 
            alpha=0.6,
            label="_nolegend_"
        )

        # ---------------------------
        # 3. Plot mean point
        # ---------------------------
        plt.plot(
            x_mean,
            y_mean,
            "o",
            color="black",
            markersize=8
        )

        # ---------------------------
        # 4. Plot CI (error bars)
        # ---------------------------
        plt.errorbar(
            x_mean,
            y_mean,
            xerr=[[x_mean - x_low], [x_high - x_mean]],
            yerr=[[y_mean - y_low], [y_high - y_mean]],
            fmt="none",
            ecolor="black",
            elinewidth=1,
            capsize=3
        )

        # ---------------------------
        # 5. Add (D,a) annotation at mean
        # ---------------------------
        plt.text(
            x_mean + 0.01,
            y_mean + 0.01,
            f"({D},{a})",
            fontsize=8
        )

    # ---------------------------
    # Diagonal reference line (y = x)
    # ---------------------------
    all_x_means = [score_dict[k][policy_name]["mean"] for k in score_dict]
    all_y_means = [score_dict[k]["lp"]["mean"] for k in score_dict]

    min_val = min(min(all_x_means), min(all_y_means))
    max_val = max(max(all_x_means), max(all_y_means))

    plt.plot([min_val, max_val], [min_val, max_val], "r--")

    # ---------------------------
    # Labels and final formatting
    # ---------------------------
    plt.xlabel(f"{policy_name.capitalize()} Policy Score")
    plt.ylabel("LP Policy Score")
    plt.title(
        f"LP vs {policy_name.capitalize()} — ({cost_criterion})"
    )
    plt.grid(alpha=0.4)

    plt.tight_layout()
    plt.savefig(
        f"compare_lp_vs_{policy_name}_{cost_criterion}.png",
        dpi=300
    )
    plt.show()

def compute_scores_dict(results):

    scores_dict = {}

    for (D, a), all_samples in results.items():

        lp_samples      = np.array(all_samples["lp"], dtype=float)
        whittle_samples = np.array(all_samples["whittle"], dtype=float)
        greedy_samples  = np.array(all_samples["greedy"], dtype=float)

        opt_min_samples = np.array(all_samples["opt_min"], dtype=float)
        opt_max_samples = np.array(all_samples["opt_max"], dtype=float)


        scores_dict[(D,a)] = {}

        for policy_name, policy_samples in {
            "lp": lp_samples,
            "whittle": whittle_samples,
            "greedy": greedy_samples
        }.items():

            # Compute score for every sample
            scores = (policy_samples - opt_min_samples) / (opt_max_samples - opt_min_samples)

            mean_val = np.mean(scores)
            std_val  = np.std(scores, ddof=1)

            ci_low  = mean_val - 1.96 * std_val / np.sqrt(num_episodes)
            ci_high = mean_val + 1.96 * std_val / np.sqrt(num_episodes)

            scores_dict[(D, a)][policy_name] = {
                "scores": scores.tolist(),
                "mean": mean_val,
                "CI": (ci_low, ci_high)
            }

    return scores_dict

def calculate_avg_cost_score():

    results = {}
    
    for D in D_values:
        for a in a_values:
    
            lp_scores = []
            whittle_scores = []
            greedy_scores = []
    
            print(f"-------------------------Calculating for D = {D}, a = {a}---------------------------------")
    
            for _ in range(num_samples):
                lp_score = []
                whittle_score = []
                greedy_score = []

                P0, P1 = initialize_transition_matrices(NUM_MACHINES = 3, NUM_DAMAGE_STATES = NUM_DAMAGE_STATES, HOMOGENEOUS=False)
                R0, R1 = initialize_reward_matrices(P0, D = D, a = a, NUM_MACHINES=3, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, HOMOGENEOUS=False)
                #opt_rewards, lp_rewards = compute_optimal_and_lp_cost(10, 1.5, P0, P1, R0, R1,discounted_prob=discounted,  max_iterations=500, gamma=discount,
                #                                                      NUM_MACHINES=NUM_MACHINES, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES)
                #lp_rewards = compute_dp_reward(P0, P1, R0, R1, policy = "lp", discount = None, time_horizon = 1000)
                lp_ordering, lp_indices_max, opt_prob = linear_program(P0, P1, R0, R1, alpha=0.333, NUM_MACHINES=3, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, discount = None, min_prob = False)
                lp_ordering, lp_indices, opt_min = linear_program(P0, P1, R0, R1, alpha=0.333, NUM_MACHINES = 3, NUM_DAMAGE_STATES = NUM_DAMAGE_STATES, discount = None, min_prob = True)
                lp_indices_max = np.reshape(lp_indices, (NUM_MACHINES, NUM_DAMAGE_STATES))
                
                for e in range(num_episodes):
                    w_indices = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES))
                    
                    lp_rewards, lp_traj = simulate_rewards(P0, P1, R0, R1, lp_indices_max, NUM_MACHINES=NUM_MACHINES, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, discount=None,
                                                        discounted=False, time_horizon=time_horizon)
                    for m in range(NUM_MACHINES):
                        w_ordering, w_indices[m] = whittle_indices(P0[m], P1[m], R0[m], R1[m], discount_factor=None)
                    whittle_rewards, whittle_traj = simulate_rewards(P0, P1, R0, R1, indices=w_indices, NUM_MACHINES=NUM_MACHINES,
                                                        NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, discount=None, discounted=False, time_horizon=time_horizon)
                    greedy_rewards, greedy_traj = simulate_greedy_damage_policy(P0, P1, R0, R1, NUM_MACHINES=NUM_MACHINES,
                                                                                NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, time_horizon=time_horizon, discount=None)
                    
                    # if discounted:
                    #     print("DISCOUNTED RESULTS")
                    #     print(f"Optimal min value = {opt_min/(1 - discount)*NUM_MACHINES}")
                    #     #print(f"DP rewards = {opt_rewards}")
                    #     print(f"LP Rewards = {lp_rewards}")
                    #     print(f"Optimal max value = {opt_prob/(1 - discount)*NUM_MACHINES}")

                    lp_policy_reward = lp_rewards/time_horizon/NUM_MACHINES
                    whittle_policy_reward = whittle_rewards/time_horizon/NUM_MACHINES
                    greedy_policy_rewards = greedy_rewards/time_horizon/NUM_MACHINES
                    print("AVERAGE COST RESULTS")
                    print(f"LP Min value = {opt_min}")
                    #print(f"Optimal Policy Rewards = {opt_rewards}")
                    print(f"LP Index Policy Rewards = {lp_policy_reward}")
                    print(f"Whittle Index Policy Rewards = {whittle_policy_reward}")
                    print(f"Greedy Policy Rewards = {greedy_policy_rewards}")
                    print(f"LP Max value = {opt_prob}")
                    print(f"lp score = {lp_score}")
                    print(f"whittle score = {whittle_score}")
                    print(f"Greedy score = {greedy_score}")

                    lp_score.append((lp_policy_reward - opt_min)/(opt_prob - opt_min))
                    greedy_score.append((greedy_policy_rewards - opt_min) / (opt_prob - opt_min))
                    whittle_score.append((whittle_policy_reward - opt_min)/(opt_prob - opt_min))

                lp_scores.append(np.mean(lp_score))
                greedy_scores.append(np.mean(greedy_score))
                whittle_scores.append(np.mean(whittle_score))

            print(f"length of lp scores = {len(lp_scores)}")

            lp_ci = confidence_interval(lp_scores)
            whittle_ci = confidence_interval(whittle_scores)
            greedy_ci = confidence_interval(greedy_scores)

            results[(D,a)] = {"lp" : {"samples" : lp_scores, "ci" : lp_ci},
                              "whittle" : {"samples" : whittle_scores, "ci" : whittle_ci},
                              "greedy" : {"samples" : greedy_scores, "ci" : greedy_ci}}

    np.save("results_dict_average_score.npy", results, allow_pickle=True)

    return results

def plot_lp_vs(results, other_policy):

    plt.figure(figsize=(8, 6))

    for (D, a), poldata in results.items():

        # ---- Raw samples ----
        lp_samples = np.array(poldata["lp"]["samples"])
        op_samples = np.array(poldata[other_policy]["samples"])

        # ---- Means ----
        lp_mean = np.mean(lp_samples)
        op_mean = np.mean(op_samples)

        # ---- CI half-widths (your format) ----
        lp_ci = poldata["lp"]["ci"]
        op_ci = poldata[other_policy]["ci"]

        # ---- Convert to (low, high) ----
        lp_low, lp_high = lp_mean - lp_ci, lp_mean + lp_ci
        op_low, op_high = op_mean - op_ci, op_mean + op_ci

        # ---- Plot sample pairs ----
        plt.scatter(lp_samples, op_samples,
                    alpha=0.6, s=25, label=f"{(D,a)} samples")

        # ---- Plot CI rectangle ----
        rect_x = [lp_low, lp_high, lp_high, lp_low, lp_low]
        rect_y = [op_low, op_low, op_high, op_high, op_low]
        plt.plot(rect_x, rect_y, 'r--', linewidth=1)

        # ---- Label with (D,a) ----
        plt.text(lp_mean, op_mean, f"({D},{a})", fontsize=9)

    # ---- Diagonal reference ----
    all_lp = np.concatenate([results[k]["lp"]["samples"] for k in results])
    all_op = np.concatenate([results[k][other_policy]["samples"] for k in results])
    min_val, max_val = min(all_lp.min(), all_op.min()), max(all_lp.max(), all_op.max())

    plt.plot([min_val, max_val], [min_val, max_val], "k--")

    plt.xlabel("LP Scores")
    plt.ylabel(f"{other_policy.capitalize()} Scores")
    plt.title(f"LP vs {other_policy.capitalize()} — Samples + CI")
    plt.grid(alpha=0.4)
    plt.tight_layout()
    plt.show()

def plot_simulations():
    for D in D_values:
        for a in a_values:

            # --- Initialize environment ---
            P0, P1 = initialize_transition_matrices(NUM_MACHINES=3, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES)
            R0, R1 = initialize_reward_matrices(P0, D=D, a=a,
                                                NUM_MACHINES=NUM_MACHINES,
                                                NUM_DAMAGE_STATES=NUM_DAMAGE_STATES)

            # --- Solve LP ---
            ordering, lp_indices, opt_val = linear_program(P0, P1, R0, R1, alpha=0.333, discount=0.95)
            w_indices = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES))
            for m in range(NUM_MACHINES):
                w_ordering, w_indices[m] = whittle_indices(P0[m], P1[m], R0[m], R1[m], discount_factor=0.95)
            lp_indices = np.reshape(lp_indices, (NUM_MACHINES, NUM_DAMAGE_STATES))

            # --- Run simulation ---
            lp_total_rewards, lp_rewards_trajectory = simulate_rewards(
                P0, P1, R0, R1, lp_indices, warmup_steps=warmup_steps,
                NUM_MACHINES=3,
                NUM_DAMAGE_STATES=8,
                discounted=True,
                time_horizon=time_horizon, discount=0.95
            )

            whittle_total_rewards, whittle_rewards_trajectory = simulate_rewards(
                P0, P1, R0, R1, w_indices, warmup_steps=warmup_steps,
                NUM_MACHINES=3,
                NUM_DAMAGE_STATES=8,
                discounted=True,
                time_horizon=time_horizon, discount=0.95
            )
            # Convert to numpy
            lp_rewards_trajectory = np.array(lp_rewards_trajectory)
            # Convert to numpy
            whittle_rewards_trajectory = np.array(whittle_rewards_trajectory)
            timesteps = np.arange(1, time_horizon - warmup_steps + 1)

            # Average reward per step
            lp_avg_rewards = lp_rewards_trajectory / NUM_MACHINES
            whittle_avg_rewards = whittle_rewards_trajectory / NUM_MACHINES

            lp_total_rewards = lp_total_rewards/NUM_MACHINES
            whittle_total_rewards = whittle_total_rewards/NUM_MACHINES

            # --- Simulated average reward at final iteration (steady state estimate) ---
            #lp_reward = avg_rewards[-1]   # final avg reward

            plt.figure(figsize=(10, 5))
            plt.plot(timesteps, lp_avg_rewards, label="LP Simulated Discounted Reward")
            plt.plot(timesteps, whittle_avg_rewards, label="Whittle Simulated Average Reward")
            plt.axhline(y=opt_val, color="red", linestyle="--",
                        label=f"LP Optimal Avg Reward: {opt_val:.4f}")
            plt.axhline(y=lp_total_rewards, color="green", linestyle=":",
                        label=f"LP Simulated Avg Reward: {lp_total_rewards:.4f}")
            plt.axhline(y=whittle_total_rewards, color="black", linestyle=":",
                        label=f"Whittle Simulated Avg Reward: {whittle_total_rewards:.4f}")
            plt.xlabel("Iteration (after warmup)")
            plt.ylabel("Average Reward")
            plt.title(f"Average Reward Convergence  (D={D}, a={a})")
            plt.grid(True)
            plt.legend()
            plt.show()

if __name__ == "__main__":

    print("INSIDE MAIN FUNCTION")
    
    cost_type = ['average', 'discounted']

    for c in cost_type: 
        if c == 'average':
            print("AVERAGE")
            discount_factor = None
        else:
            print("DISCOUNTED")
            discount_factor = 0.95
        
        filename = f"rewards_results_dict_{c}_final.npy"

        # Load or compute reward data
        if os.path.exists(filename):
            results = np.load(filename, allow_pickle=True).item()
            print("Loaded:", filename)
        else:

            results = calculate_compare_rewards(discount_factor=discount_factor,
                                                 num_samples=num_samples, num_episodes=num_episodes)
                    #np.save(filename, results, allow_pickle=True)

            # Convert rewards → scores
            score_dict = compute_scores_dict(results)

            # Plot LP vs each policy
            compare_lp_vs("greedy", score_dict, c)
            compare_lp_vs("whittle", score_dict, c)
   
    
    #plot_simulations()

    """
    results = calculate_avg_cost_score()
    plot_lp_vs(results, "greedy")
    plot_lp_vs(results, "whittle")

    """
    
    """discount_modes = [None]
    
    for d in discount_modes:
        
        for D,a in zip(D_values, a_values):

            print(f"-------------------------- D={D}, a = {a}----------------------------")
            print(f"FOR HOMOGENEOUS MACHINES")
    """        
    """
            P0, P1 = initialize_transition_matrices(NUM_MACHINES=3, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES,
                        HOMOGENEOUS=True)
            R0, R1 = initialize_reward_matrices(P0, D=D, a=a, NUM_MACHINES=3, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES,
                    HOMOGENEOUS=True)
            print(f"Passive Transition matrix = {P0}")
            print(f"Active Transition matrix = {P1}")
            print(f"Passive Reward matrix = {R0}")
            print(f"Active reward matrix = {R1}")

            w_indices = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES))
            w_ordering = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES))

            for m in range(NUM_MACHINES):
                w_ordering[m], w_indices[m] = whittle_indices(P0[m], P1[m], R0[m], R1[m], discount_factor=d)

            print(f"Whittle Indices = {w_indices}")
            print(f"Whittle ordering = {w_ordering}")

            lp_ordering, lp_indices, lp_max = linear_program(P0, P1, R0, R1, alpha = 0.333, NUM_MACHINES=3, NUM_DAMAGE_STATES=8, discount = d, min_prob=False)

            print(f"lp ordering with three machines = {lp_ordering}")
            print(f"lp indices for three machines = {lp_indices}")
            print(f"LP Optimal Value for three machine = {lp_max}")

            P0_single, P1_single, R0_single, R1_single = P0[0], P1[0], R0[0], R1[0]
            lp_ordering_single, lp_indices_single, lp_max_single = linear_program(P0_single, P1_single, R0_single, R1_single, alpha = 0.333, NUM_MACHINES=1, NUM_DAMAGE_STATES=8, discount = d, min_prob=False)

            print(f"lp ordering with one machine = {lp_ordering_single}")
            print(f"lp indices for one machine = {lp_indices_single}")
            print(f"LP Optimal Value for one machine = {lp_max_single}")
            """
            

    

"""def calculate_compare_rewards(discount_factor):

    results = {}
    if discount_factor == None:
        print("==============================AVERAGE COST===============================")
        discounted = False
    else:
        print("==============================DISCOUNTED COST============================")
        discounted = True

    for D in D_values:
        for a in a_values:

            print(f"---- Running (D={D}, a={a}) ----")

            # For each (D, a), store everything
            lp_rewards_list = []
            whittle_rewards_list = []
            greedy_rewards_list = []

            lp_traj_list = []
            whittle_traj_list = []
            greedy_traj_list = []

            opt_min_list = []
            opt_max_list = []
            P0, P1 = initialize_transition_matrices(NUM_MACHINES=3, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES,
                    HOMOGENEOUS=True)
            R0, R1 = initialize_reward_matrices(P0, D=D, a=a, NUM_MACHINES=3, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES,
                    HOMOGENEOUS=True)
            print(f"Passive Transition matrix = {P0}")
            print(f"Active Transition matrix = {P1}")
            print(f"Passive Reward matrix = {R0}")
            print(f"Active reward matrix = {R1}")

            w_indices = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES))
            w_ordering = np.zeros((NUM_MACHINES, NUM_DAMAGE_STATES))

            for m in range(NUM_MACHINES):
                w_ordering[m], w_indices[m] = whittle_indices(P0[m], P1[m], R0[m], R1[m], discount_factor)

            # LP solve (max)
            lp_ordering, lp_indices_max, opt_max = linear_program(P0, P1, R0, R1, alpha=0.333, NUM_MACHINES=3,NUM_DAMAGE_STATES=NUM_DAMAGE_STATES,
                                            discount=discount_factor,min_prob=False)
            # LP solve (min)
            _, lp_indices_min, opt_min = linear_program(P0, P1, R0, R1, alpha=0.333, NUM_MACHINES=3, NUM_DAMAGE_STATES=NUM_DAMAGE_STATES,
                    discount=discount_factor, min_prob=True)

            print(f"whittle ordering = {w_ordering}")
            # print(f"lp ordering = {lp_ordering}")
            # print(f"lp indices = {lp_indices_max}")

            lp_indices = np.reshape(lp_indices_max, (NUM_MACHINES, NUM_DAMAGE_STATES))

            if discounted:
                opt_min = opt_min/ (1 - discount_factor) * NUM_MACHINES
                opt_max = opt_max / (1 - discount_factor) * NUM_MACHINES

            lp_rewards_ep = []
            whittle_rewards_ep = []
            greedy_rewards_ep = []

            lp_traj_ep = []
            whittle_traj_ep = []
            greedy_traj_ep = []

            for e in range(num_episodes):
                # LP trajectory
                lp_reward, lp_traj = simulate_rewards(P0, P1, R0, R1, lp_indices, NUM_MACHINES=NUM_MACHINES,
                                    NUM_DAMAGE_STATES=NUM_DAMAGE_STATES, discount=discount_factor, discounted=discounted,
                                      time_horizon=time_horizon)

                whittle_reward, whittle_traj = simulate_rewards(P0, P1, R0, R1,w_indices,NUM_MACHINES,NUM_DAMAGE_STATES,
                    discount=discount_factor, discounted=discounted, time_horizon=time_horizon)

                # Greedy trajectory
                greedy_reward, greedy_traj = simulate_greedy_damage_policy(P0, P1, R0, R1,NUM_MACHINES,NUM_DAMAGE_STATES,
                    time_horizon=time_horizon,discount=discount_factor,discounted=discounted)

                # Normalize LP min/max for comparison
                if not discounted:
                    lp_reward = lp_reward/time_horizon/NUM_MACHINES
                    whittle_reward = whittle_reward/time_horizon/NUM_MACHINES
                    greedy_reward = greedy_reward/time_horizon/NUM_MACHINES

                print("=============================================")
                print(f"LP Problem Minimum Value = {opt_min}")
                print(f"LP Policy rewards = {lp_reward}")
                print(f"Whittle Policy Reward = {whittle_reward}")
                print(f"Greedy policy reward = {greedy_reward}")
                print(f"LP Problem Maximum Value = {opt_max}")
                print("==============================================")

                # Store rewards
                lp_rewards_ep.append(lp_reward)
                whittle_rewards_ep.append(whittle_reward)
                greedy_rewards_ep.append(greedy_reward)

                # Store trajectories
                lp_traj_ep.append(lp_traj)
                whittle_traj_ep.append(whittle_traj)
                greedy_traj_ep.append(greedy_traj)

            # Store LP min/max
            opt_min_list.append(opt_min)
            opt_max_list.append(opt_max)

            lp_rewards_list      = float(np.mean(lp_rewards_ep))
            whittle_rewards_list = float(np.mean(whittle_rewards_ep))
            greedy_rewards_list  = float(np.mean(greedy_rewards_ep))

            # === Trajectories: take episode-wise average (elementwise mean) ===
            lp_traj_list      = np.mean(lp_traj_ep, axis=0)
            whittle_traj_list = np.mean(whittle_traj_ep, axis=0)
            greedy_traj_list  = np.mean(greedy_traj_ep, axis=0)

            # Save everything for this (D,a)
            results[(D, a)] = {
                "lp_rewards": lp_rewards_list,
                "lp_traj": lp_traj_list,

                "whittle_rewards": whittle_rewards_list,
                "whittle_traj": whittle_traj_list,

                "greedy_rewards": greedy_rewards_list,
                "greedy_traj": greedy_traj_list,

                "opt_min_values": opt_min_list,
                "opt_max_values": opt_max_list
            }

    # Save the complete dictionary
    if discounted:
        np.save("rewards_dict_discounted_cost.npy", results, allow_pickle=True)
    else:
        np.save("rewards_dict_average_cost.npy", results, allow_pickle=True)
    return results
"""




