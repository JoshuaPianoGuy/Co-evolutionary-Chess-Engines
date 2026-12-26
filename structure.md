## Main
The loop for running the co-evolution:
i) Create population of black and white engines
ii) Pair them up, update the weights per move and choose parents for seeding the next population
iii) Repeat for maybe 100 generations

## Engine
Each black and white engine is an object of this class. The neural network structure, weights, per-move weight updates (using stockfish) and move prediction happen here. The bulletchess library is used for speed.

With each move, there's a 2-3 ply look ahead for prediciting the next move and to help evolve the value head.

## Evolution Manager
This manages each generation, ranking and crossover.
Maintain a few of the best solutions (hall of fame) to keep points on the landscape are shown to be better than some others, pair and rank engines from the opposing
populations and do the crossover and mutation for the population of the next generation