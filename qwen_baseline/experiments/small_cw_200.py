from attacks import targeted_cw_l2, untargeted_cw_l2, targeted_pgd_cw, untargeted_pgd_cw

model = "4B"
dataset = "small_check"
shards = 1
time_limit = "04:30:00"


def experiment(run):
    # C&W L2 counts steps per search round. Checkpoints count total updates.
    checkpoints = [1, 10, 20, 40, 80, 120, 160, 200]
    for method in [untargeted_cw_l2, targeted_cw_l2]:
        run(method, steps=40, binary_search_steps=5, checkpoints=checkpoints)
    for method in [untargeted_pgd_cw, targeted_pgd_cw]:
        run(method, steps=200, step_size=0.25/255, epsilon=4/255, checkpoints=checkpoints)
