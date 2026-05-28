import zombie

class SolverZombie:
    def __init__(self):
        self.solver = zombie.Solver()

    def solve(self, pde: zombie.PDE):
        return self.solver.solve(pde)