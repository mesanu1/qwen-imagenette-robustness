"""Build the manifest locally with python3 lab/select_smallest.py --split val."""
from attacks import targeted_cropa, untargeted_cropa
from experiments.small_cropa import prompts

model = "4B"
dataset = "smallest10_val"
shards = 4
time_limit = "00:30:00"


def experiment(run):
    for method in [untargeted_cropa, targeted_cropa]:
        run(method, prompts=prompts, system_prompts=None,
            steps=200, step_size=0.25/255, epsilon=4/255,
            prompt_step_size=0.001, prompt_interval=5, checkpoints=[20, 50, 100, 200])
