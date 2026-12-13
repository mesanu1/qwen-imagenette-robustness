from attacks import untargeted_apgd

model = "4B"
dataset = "small_check"
shards = 1
time_limit = "06:00:00"


def experiment(run):
    # Auto-PGD's schedule depends on total steps. Start each budget from clean pixels.
    for steps in [1, 5, 10, 20, 50, 100, 200, 400, 800, 1600]:
        run(untargeted_apgd, epsilon=4/255, steps=steps, checkpoints=[steps])
