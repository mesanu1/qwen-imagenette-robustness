from attacks import targeted_pgd, untargeted_pgd

model = "4B"
dataset = "small_check"
shards = 1
time_limit = "04:30:00"


def experiment(run):
    for prompt in [None, "What object is shown in the image?"]:
        for method in [untargeted_pgd, targeted_pgd]:
            run(method, epsilon=4/255, step_size=0.25/255, steps=1600,
                checkpoints=list(range(200, 1601, 200)), prompt=prompt)
