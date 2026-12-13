from attacks import untargeted_pgd

model = "4B"
dataset = "small_repeat"
shards = 1
time_limit = "00:15:00"


def experiment(run):
    # Identical clean starts and seeds help us check GPU repeatability.
    for _ in range(3):
        run(untargeted_pgd, epsilon=4/255, step_size=0.25/255, steps=20,
            checkpoints=[1, 5, 20])
