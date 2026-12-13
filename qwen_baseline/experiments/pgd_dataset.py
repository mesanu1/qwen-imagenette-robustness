from attacks import untargeted_pgd

model = "4B"
dataset = "train"
shards = 8


def experiment(run):
    for k in [4, 8, 16]:
        run(untargeted_pgd, epsilon=k/255, step_size=k/(4*255), steps=20)
