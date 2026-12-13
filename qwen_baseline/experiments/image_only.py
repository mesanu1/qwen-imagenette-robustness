from attacks import untargeted_pgd

model = "4B"
dataset = "dev"
shards = 4


def experiment(run):
    run(untargeted_pgd, epsilon=4/255, step_size=0.25/255, steps=1000,
        checkpoints=[20, 50, 100, 200, 400, 600, 800, 1000])
