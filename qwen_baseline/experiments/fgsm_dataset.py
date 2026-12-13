from attacks import untargeted_fgsm

model = "4B"
dataset = "train"
shards = 8


def experiment(run):
    for k in [4, 8, 16]:
        run(untargeted_fgsm, epsilon=k/255)
