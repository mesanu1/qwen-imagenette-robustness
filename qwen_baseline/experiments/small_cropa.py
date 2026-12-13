from attacks import targeted_cropa, untargeted_cropa

model = "4B"
dataset = "small_check"
shards = 1
time_limit = "02:00:00"

prompts = [
    "What object is shown in the image?",
    "Name the main subject of this photo.",
    "What is pictured here? Answer with a short label.",
    "Identify the central object.",
    "Give a short name for what you see.",
]


def experiment(run):
    for method in [untargeted_cropa, targeted_cropa]:
        run(method, prompts=prompts, steps=200, step_size=0.25/255, epsilon=4/255,
            prompt_step_size=0.001, prompt_interval=5, checkpoints=[20, 50, 100, 200])
