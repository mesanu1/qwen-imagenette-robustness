from attacks import untargeted_fgsm, untargeted_pgd

model = "4B"
dataset = "example"
shards = 1


def experiment(run):
    for k in [4, 8, 12, 16, 20]:
        run(untargeted_fgsm, epsilon=k/255)
    run(untargeted_pgd, epsilon=4/255, step_size=1/255, steps=20)
