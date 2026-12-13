from attacks import targeted_fgsm

model = "4B"
dataset = "dev"
shards = 4


def experiment(run):
    run(targeted_fgsm, epsilon=4/255)
