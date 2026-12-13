from attacks import targeted_cw_l2, untargeted_cw_l2, targeted_pgd_cw, untargeted_pgd_cw

model = "4B"
dataset = "small_check"
shards = 1
time_limit = "04:30:00"


def experiment(run):
    # L2 checkpoints count Adam updates across the five search rounds.
    for method in [untargeted_cw_l2, targeted_cw_l2]:
        run(method, steps=20, binary_search_steps=5, checkpoints=[20, 40, 60, 80, 100])
    for method in [untargeted_pgd_cw, targeted_pgd_cw]:
        run(method, steps=20, step_size=0.25/255, epsilon=4/255, checkpoints=[1, 5, 20])
