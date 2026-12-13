from attacks import untargeted_veattack

model = "4B"
dataset = "small_check"
shards = 1
time_limit = "00:30:00"


def experiment(run):
    run(untargeted_veattack, epsilon=4/255, step_size=1/255, steps=100,
        checkpoints=[1, 10, 20, 50, 100], seed=0)
