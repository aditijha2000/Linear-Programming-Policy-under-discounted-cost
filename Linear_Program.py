import pulp 
from pulp import *
import builtins
from pulp import LpProblem, LpVariable, lpSum
import numpy as np
import markovianbandit as bandit

from transition_matrices import flattenend_matrix

def linear_program(P0, P1, R0, R1, alpha, NUM_MACHINES = 3, NUM_DAMAGE_STATES = 8, discount = None, min_prob = False):

    print(f"Number of machines = {NUM_MACHINES}")
    print(f"Number of damage states = {NUM_DAMAGE_STATES}")

    print(f"initial shape of transition matrices = {P0.shape}, {P1.shape}")
    print(f"Initial shape of reward matrices = {R0.shape}, {R1.shape}")

    if len(P0.shape) == 3:
        P0, P1, R0, R1 = flattenend_matrix(P0), flattenend_matrix(P1), flattenend_matrix(R0), flattenend_matrix(R1)
    print(f"Shape after flattening = {P0.shape}, {P1.shape}")
    print(f"Shape after flattening = {R0.shape}, {R1.shape}")

    n = len(R0)
    states = range(0, n)
    actions = range(0, 2)

    P = [P0, P1]
    R = [R0, R1]

    initial_state = [0, 0, 0]
    phi_s = 0.0

    if min_prob:
        print("Minimizing")
        prob = LpProblem("lp1", LpMinimize)
    else:
        print("Maximizing")
        prob = LpProblem("LP1", LpMaximize)

    if discount is not None:
        print("In discounted linear program")
        variables = LpVariable.dicts("Y", (states, actions), lowBound=0.0, upBound=1.0)
        prob += lpSum([R[a][s]*variables[s][a] for a in actions for s in states])
        prob += lpSum([variables[s][1] for s in states]) == alpha
        for m in range(NUM_MACHINES):
            machine_states = list(range(m * NUM_DAMAGE_STATES, (m + 1) * NUM_DAMAGE_STATES))
            #print(f"machine states = {machine_states}")
            for d in range(NUM_DAMAGE_STATES):
                #print(f"d = {d}, initial_state[{m}] = {initial_state[m]}")
                phi_s = 1.0 if d == initial_state[m] else 0.0
                #print(f"phi_s = {phi_s}")
                prob += (
                        lpSum([variables[m * NUM_DAMAGE_STATES + d][a] for a in actions])
                        == discount * lpSum([
                            variables[dd][a] * P[a][dd][m * NUM_DAMAGE_STATES + d]
                            for dd in machine_states for a in actions
                        ]) + (1 - discount) * phi_s / NUM_MACHINES
                    )
        
        prob.solve(PULP_CBC_CMD(msg=1))
        prob.writeLP("debug_model.lp")
        opt_prob = value(prob.objective)
        print(f"Total number of constraints = {len(prob.constraints)}")
        for name, constraint in prob.constraints.items():
            print(f"{name}: {constraint}")
        name,c = list(prob.constraints.items())[0]
        gamma = c.pi
        T = 1000
        V = np.zeros((T+1, len(R0)))
        Q = np.zeros((T+1, 2, len(R0)))
        I = np.zeros(len(R0))

        for t in range(T):
            t = T-t-1
            for a in actions:
                for s in states:
                    Q[t][a][s] = R[a][s] - a*gamma + discount * sum(V[t+1][ss]*P[a][s][ss] for ss in states)
            for s in states:
                V[t][s] = max(Q[t][0][s], Q [t][1][s])
        for s in states:
            I[s] = Q[0][0][s] - Q[0][1][s]
            if abs(I[s]) < 5*1e-7:
                I[s] = 0
        
    else:
        print("In average cost linear program")
        variables = LpVariable.dicts("Y", (states, actions), lowBound=0.0, upBound=1.0)
        prob += lpSum([R[a][s]*variables[s][a] for a in actions for s in states])
        prob += lpSum([variables[s][1] for s in states]) == alpha
        for m in range(NUM_MACHINES):
            machine_states = range(m * NUM_DAMAGE_STATES , (m + 1)*NUM_DAMAGE_STATES)
            for d in range(NUM_DAMAGE_STATES):
                lhs = lpSum([variables[m * NUM_DAMAGE_STATES + d][a] for a in actions])
                rhs = lpSum([
                    variables[ss][a] * P[a][ss][m * NUM_DAMAGE_STATES + d]
                    for a in actions for ss in machine_states
                ])
                # print(f"Constraint for m={m}, d={d}:")
                # print(f"LHS = {lhs}")
                # print(f"RHS = {rhs}\n")
                prob += (lhs == rhs)

        # this constraint has to be changed
        for m in range(NUM_MACHINES):
            machine_states = range(m * NUM_DAMAGE_STATES, (m+1) * NUM_DAMAGE_STATES)
            prob += lpSum(variables[s][a] for s in machine_states for a in actions) == 1/NUM_MACHINES
        
        prob.solve(PULP_CBC_CMD(msg=1))
        opt_prob = value(prob.objective)
        print(f"Total number of constraints = {len(prob.constraints)}")
        for name, constraint in prob.constraints.items():
            print(f"{name}: {constraint}")
        name,c = list(prob.constraints.items())[0]
        gamma = c.pi
        T = 1000
        V = np.zeros((T+1,len(R0)))
        Q = np.zeros((T,2,len(R0)))
        I = np.zeros(len(R0))

        for t in range(T):
            t = T-t-1
            for a in actions:
                for s in states:
                    Q[t][a][s] = R[a][s] - a*gamma + sum(V[t+1][ss]*P[a][s][ss] for ss in states)
            for s in states:
                V[t][s] = max(Q[t][0][s], Q[t][1][s])
        for s in states:
            I[s] = Q[0][1][s] - Q[0][0][s]
            if abs(I[s]) < 5*1e-7:
                I[s] = 0
    
    print("--------------------variables -------------------")
    for s in states:
        for a in actions:
            print(f"Y[{s}][{a}] = {variables[s][a].varValue}")
    print(f"---------------------lp ordering = {list(np.argsort(-I))}------------------")
    print(f"---------------------lp indices = {I}-------------------------")
    return list(np.argsort(-I)), I, opt_prob
