import numpy as np

def simulate_rewards(P0, P1, R0, R1, indices,warmup_steps, NUM_MACHINES = 3, NUM_DAMAGE_STATES = 8, discounted = False, discount = None, time_horizon = 1000):
    total_rewards = 0
    rewards_trajectory = []
    state = [0] * NUM_MACHINES
    

    for t in range(1, time_horizon + 1):
        
        machine_indices = [indices[m][state[m]] for m in range(NUM_MACHINES)]
        selected_machine = np.argmax(machine_indices) #if np.max(machine_indices) > 0 else None

        reward = 0.0 
        probs = []
        new_states = []

        for m in range(NUM_MACHINES):
            if m == selected_machine:
                reward += R1[m][state[m]]
                probs = P1[m][state[m]]
            else:
                reward += R0[m][state[m]]
                probs = P0[m][state[m]]
            
            new_state = np.random.choice(NUM_DAMAGE_STATES, p = probs)
            new_states.append(new_state)
        state = new_states
        if t % 100 == 0:
            print(f"iteration = {t}, total_rewards = {total_rewards}")
        if t > warmup_steps:
            if discounted:
                total_rewards += (discount ** (t - warmup_steps - 1)) * reward
                rewards_trajectory.append(total_rewards)
            else:
                total_rewards += reward
                rewards_trajectory.append(total_rewards)

    return total_rewards, rewards_trajectory

def simulate_greedy_damage_policy(P0, P1, R0, R1, NUM_MACHINES, NUM_DAMAGE_STATES, warmup_steps, 
                                  time_horizon=100, discount=None, discounted=False):
    
    total_rewards = 0.0
    rewards_trajectory = []
    state = [0] * NUM_MACHINES  # start with all machines in state 0 (healthy)

    for t in range(1, time_horizon + 1):
        # --- Greedy selection: machine with highest damage state ---
        selected_machine = np.argmax(state)

        reward = 0.0
        new_states = []

        for m in range(NUM_MACHINES):
            if m == selected_machine:
                reward += R1[m][state[m]]    # reward when active
                probs = P1[m][state[m]]      # transition when active
            else:
                reward += R0[m][state[m]]    # reward when passive
                probs = P0[m][state[m]]      # transition when passive

            new_state = np.random.choice(NUM_DAMAGE_STATES, p=probs)
            new_states.append(new_state)

        state = new_states

        # --- Update total rewards ---
        if t > warmup_steps:
            if discounted:
                total_rewards += (discount ** (t - warmup_steps - 1)) * reward
            else:
                total_rewards += reward

        rewards_trajectory.append(total_rewards)

        if t % 100 == 0:
            print(f"Iteration = {t}, Total Rewards = {total_rewards:.4f}, State = {state}")
    

    return total_rewards, rewards_trajectory

