"""Build the ten-photo manifest with python3 lab/select_smallest.py before use."""
from attacks import targeted_pgd, targeted_pgd_margin, untargeted_pgd, untargeted_pgd_margin

model = "4B"
dataset = "smallest10"
shards = 4
time_limit = "00:50:00"


def experiment(run):
    # Same originals, targets, step sizes and checkpoints. Only the objective changes.
    for method in [untargeted_pgd, untargeted_pgd_margin, targeted_pgd, targeted_pgd_margin]:
        run(method, epsilon=4/255, step_size=0.25/255, steps=200,
            checkpoints=[1, 10, 20, 40, 80, 120, 160, 200])
