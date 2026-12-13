from attacks import targeted_apgd, untargeted_apgd

model = "4B"
dataset = "small_check"
shards = 1
time_limit = "04:30:00"


def experiment(run):
    # Match small_1600. Auto-PGD chooses the step size.
    for prompt in [None, "What object is shown in the image?"]:
        for method in [untargeted_apgd, targeted_apgd]:
            run(method, epsilon=4/255, steps=1600,
                checkpoints=list(range(200, 1601, 200)), prompt=prompt)
