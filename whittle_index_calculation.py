import markovianbandit as bandit
import matplotlib.pyplot as plt
import numpy as np

def whittle_indices(P0, P1, R0, R1, discount_factor):
  model = bandit.restless_bandit_from_P0P1_R0R1(P0, P1, R0, R1)
  if discount_factor is not None:
      whittle_indices = model.whittle_indices(discount=discount_factor)
  else:
      whittle_indices = model.whittle_indices()
  return list(np.argsort(- whittle_indices)), whittle_indices