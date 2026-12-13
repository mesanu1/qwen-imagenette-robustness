from attacks import untargeted_pgd

model = "8B"
dataset = "dev"
shards = 16


def experiment(run):
    for alpha in [0.25, 0.5, 1, 2]:
        run(untargeted_pgd, epsilon=4/255, step_size=alpha/255, steps=1000,
            checkpoints=[20, 50, 100, 200, 400, 600, 800, 1000])
