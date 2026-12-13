from attacks import untargeted_pgd

model = "4B"
dataset = "example"
shards = 1
stop_on_change = True


def experiment(run):
    # Ascending budgets avoid assuming that success is monotone.
    for k in range(1, 256):
        run(untargeted_pgd, epsilon=k/255, step_size=k/(4*255), steps=20)
