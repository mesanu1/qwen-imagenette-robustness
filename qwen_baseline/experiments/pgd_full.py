from attacks import untargeted_pgd

model = "4B"
dataset = "train"
shards = 32


def experiment(run):
    run(untargeted_pgd, epsilon=4/255, step_size=0.5/255, steps=600)
