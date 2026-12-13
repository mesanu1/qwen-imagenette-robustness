from attacks import untargeted_fgsm

model = "4B"
dataset = "example"
shards = 1
stop_on_change = True


def experiment(run):
    # Ascending budgets avoid assuming that success is monotone.
    for k in range(1, 256):
        run(untargeted_fgsm, epsilon=k/255)
