from attacks import untargeted_pgd

model = "4B"
dataset = "dev"
shards = 8


def experiment(run):
    for alpha in [0.5, 2]:
        run(untargeted_pgd, epsilon=4/255, step_size=alpha/255, steps=400,
            checkpoints=[100, 200, 400])
