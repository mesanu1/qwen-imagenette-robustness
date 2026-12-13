from attacks import untargeted_fgsm

model = "4B"
dataset = "dev"
shards = 4


def experiment(run):
    run(untargeted_fgsm, epsilon=4/255)
