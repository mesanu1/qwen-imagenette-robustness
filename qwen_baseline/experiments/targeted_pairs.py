from attacks import targeted_fgsm, targeted_pgd

model = "4B"
dataset = "pairs"
shards = 32


def experiment(run):
    run(targeted_fgsm, epsilon=4/255)
    run(targeted_pgd, epsilon=4/255, step_size=0.5/255, steps=800,
        checkpoints=[10, 50, 100, 200, 400, 600, 800])
