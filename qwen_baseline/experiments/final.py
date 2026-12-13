"""Final 4B study. One clean prediction, one random control and eight paired methods."""
import hashlib
import json

import attacks as a

model = "4B"
dataset = "proposed_val180"
shards = 12
time_limit = "08:00:00"

questions = [
    "What object is shown in the image?",
    "Name the main subject of this photo.",
    "What is pictured here? Answer with a short label.",
    "Identify the central object.",
    "Give a short name for what you see.",
    "Which object stands out most in this picture?",
    "If you had to give this image a label, what would it be?",
    "What is the photographer focusing on?",
    "Give the common name of the object in view.",
    "What does this photograph show? Answer in a few words.",
]


def select_images(read, classes):
    # Regenerate the local manifest on either cluster without shipping validation data in Git.
    try:
        rows = build_manifest(read, classes)
    except FileNotFoundError:
        rows = read(dataset, classes)
    # The first 180 original rows preserve two examples per ordered class pair.
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if digest != "42bba6768b4eb35f268fcccae0948d9f49047df6168853f45c2daf49ab1f43db":
        raise ValueError("Selection differs from the reviewed Imagenette manifest")
    return rows


def build_manifest(read, classes):
    validation = read("val", classes)
    excluded = {r["path"] for r in read("smallest10_val", classes)}
    by_class = []
    for label in classes:
        pool = [r for r in validation if r["label"] == label and r["path"] not in excluded]
        pool.sort(key=lambda r: hashlib.sha256(("4710/image/" + r["path"]).encode()).digest())
        targets = [t for t in classes if t != label] * 2
        by_class.append([dict(row, target=t, example="1" if i == 0 else "0")
                         for i, (row, t) in enumerate(zip(pool, targets))])
    return [row for group in zip(*by_class) for row in group]


def experiment(run, evaluation_prompt):
    eps, alpha = 4/255, 0.25/255
    q1 = questions[0]
    short = dict(epsilon=eps, steps=200, checkpoints=[20, 50, 100, 200], use_best=False)
    long = dict(epsilon=eps, step_size=alpha, steps=1000, prompts=questions,
                checkpoints=[20, 50, 100, 200, 400, 600, 800, 1000], prompt_interval=5, seed=0)

    run(a.random_noise, study_id="noise", epsilon=eps, seed=0)
    # Run untargeted first, then targeted with the same settings.
    for pgd, cropa, fgsm, apgd, margin in [
        (a.untargeted_pgd, a.untargeted_cropa, a.untargeted_fgsm, a.untargeted_apgd, a.untargeted_pgd_margin),
        (a.targeted_pgd, a.targeted_cropa, a.targeted_fgsm, a.targeted_apgd, a.targeted_pgd_margin),
    ]:
        run(pgd, study_id="A0", prompt=evaluation_prompt, step_size=alpha, **short)
        run(pgd, study_id="A1", prompt=None, step_size=alpha, **short)
        run(pgd, study_id="A2", prompt=q1, step_size=alpha, **short)
        # Zero prompt step freezes the questions while keeping the same sampled order.
        run(cropa, study_id="A3", prompt_step_size=0, **long)
        run(cropa, study_id="A4", prompt_step_size=0.001, **long)
        run(fgsm, study_id="A5", prompt=q1, epsilon=eps)
        run(apgd, study_id="A6", prompt=q1, **short)
        run(margin, study_id="A7", prompt=q1, step_size=alpha, **short)
