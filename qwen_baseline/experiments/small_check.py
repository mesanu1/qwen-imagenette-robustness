from attacks import targeted_fgsm, targeted_pgd, untargeted_fgsm, untargeted_pgd

model = "4B"
dataset = "small_check"
shards = 1
time_limit = "00:30:00"


def experiment(run):
    for prompt in [None, "What object is shown in the image?"]:
        for method in [untargeted_fgsm, targeted_fgsm]:
            run(method, epsilon=4/255, prompt=prompt)
        for method in [untargeted_pgd, targeted_pgd]:
            run(method, epsilon=4/255, step_size=0.25/255, steps=20,
                checkpoints=[1, 5, 20], prompt=prompt)
