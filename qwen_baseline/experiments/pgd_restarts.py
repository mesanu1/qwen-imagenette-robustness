from attacks import untargeted_pgd

model = "4B"
dataset = "dev"
shards = 8


def experiment(run):
    for seed in [101, 202, 303]:
        for alpha in [0.25, 0.5]:
            run(untargeted_pgd, epsilon=4/255, step_size=alpha/255, steps=100, seed=seed)
