from attacks import untargeted_pgd

model = "4B"
dataset = "dev"
shards = 8


def experiment(run):
    # Use the same images and settings in both conditions.
    for prompt in [None, "What object is shown in the image?"]:
        run(untargeted_pgd, epsilon=4/255, step_size=0.25/255, steps=1000,
            checkpoints=[20, 50, 100, 200, 400, 600, 800, 1000], prompt=prompt)
