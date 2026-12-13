from attacks import untargeted_pgd

model = "4B"
dataset = "repeat"
shards = 1


def experiment(run):
    for _ in range(3):
        run(untargeted_pgd, epsilon=4/255, step_size=1/255, steps=20)
