"""One Slurm shard. Use the frozen plan, call the selected functions, then score."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from PIL import Image, ImageOps

import attacks


@torch.no_grad()
def evaluate(model, processor, text, image, plan, label, target):
    # All conditions use the same evaluation prompt. A0 also uses it for optimization.
    inputs = processor(text=[text], images=[image], do_rescale=isinstance(image, Image.Image),
                       input_data_format="channels_first", return_tensors="pt").to(model.device)
    length = inputs["input_ids"].shape[1]
    output = model.generate(**inputs, **plan["generation"])
    raw = processor.decode(output[0, length:], skip_special_tokens=True)
    lookup = {c.lower(): c for c in plan["classes"]}
    result = dict(raw=raw, prediction=lookup.get(raw.strip().lower(), ""))
    if plan["name"] in ("apgd_convergence", "smallest_margin", "final") and "image_grid_thw" in inputs:
        # Use the actual patch grid after Qwen's dynamic resize.
        _, h, w = inputs["image_grid_thw"][0].tolist()
        patch = processor.image_processor.patch_size
        result["processed_size"] = [w * patch, h * patch]
        result["image_tokens"] = h * w // processor.image_processor.merge_size**2
    for field, name in [("source_nll", label), ("target_nll", target)]:
        if name:
            ids = processor.tokenizer(name, add_special_tokens=False, return_tensors="pt").input_ids
            loss = attacks.answer_loss(model, inputs, ids.to(model.device))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite evaluation loss")
            result[field] = loss.item()
    return result


def score(model, processor, plan, text, row, target, original, x, epsilon, save):
    if x.shape != original.shape or not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Invalid RGB candidate")
    linf = (x - original).abs().max().item()
    # With a fractional budget, rounding must not add an extra pixel level.
    # C&W L2 has no per-pixel cap. Preserve the rounded result and measure both norms.
    limit = 255 if epsilon is None else math.floor(epsilon * 255 + 1e-6)
    clean = (original * 255).round()
    rgb = (x * 255).round().clamp(min=clean - limit, max=clean + limit)
    png_linf = int((rgb - clean).abs().max().item())
    if epsilon is not None and (linf > epsilon + 1e-6 or png_linf > limit):
        raise ValueError("Pixel budget exceeded")
    picture = Image.fromarray(rgb.byte().permute(1, 2, 0).cpu().numpy())
    if save:
        picture.save(save)
    return dict(float_linf=linf, uint8_linf_255=png_linf,
                float_l2=torch.linalg.vector_norm(x - original).item(),
                uint8_l2=torch.linalg.vector_norm(rgb - clean).item() / 255,
                float=evaluate(model, processor, text, x, plan, row["label"], target),
                uint8=evaluate(model, processor, text, picture, plan, row["label"], target))


def run_image(model, processor, plan, text, image, row, folder, index, progress=None):
    image_start = time.monotonic()
    original = attacks.pixels(image, model.device)
    example = row["example"] == "1" or plan["pilot"]
    clean = score(model, processor, plan, text, row, row["target"], original, original,
                  0, folder / f"{index}-clean.png" if example else None)
    records = []
    for number, case in enumerate(plan["cases"]):
        params = case["params"].copy()
        target = params.get("target", row["target"])
        if case["targeted"]:
            params["target"] = target
        elif case.get("use_true_label") or ("prompts" not in params and not case.get("vision_only")
                                           and case["method"] != "random_noise"):
            params["label"] = row["label"]
        if params.get("seed") is not None:
            # Reproduce each image's random start or CroPA question order.
            params["seed"] += int(hashlib.sha256(row["path"].encode()).hexdigest()[:8], 16)
        torch.manual_seed(20261115)
        start = time.monotonic()
        method = getattr(attacks, case["method"])
        if progress and "steps" in params:
            params["progress"] = lambda step: progress("optimizing", number, step)
        output = method(model, processor, image, **params)
        if plan["name"] == "final" and model.device.type == "cuda":
            torch.cuda.synchronize()
        if "checkpoints" in params:
            images, trace = output
        else:
            images, trace = {params.get("steps", 1): output}, []
        seconds = time.monotonic() - start

        # All candidates for this trajectory have been chosen before classification.
        if progress:
            progress("scoring", number, params.get("steps", 1) * params.get("binary_search_steps", 1))
        score_start = time.monotonic()
        scores = {}
        for step, candidate in images.items():
            save = folder / f"{index}-case{number}-step{step}.png" if example else None
            scores[step] = score(model, processor, plan, text, row, target, original,
                                 candidate, params.get("epsilon"), save)
        records.append(dict(case=number, target=target, seconds=seconds, trace=trace,
                            scoring_seconds=time.monotonic() - score_start,
                            checkpoints=scores, seed=params.get("seed")))
        if plan["stop_on_change"] and scores[max(scores)]["uint8"]["prediction"] != clean["uint8"]["prediction"]:
            break
        del candidate, images, output
    return dict(index=index, path=row["path"], label=row["label"], clean=clean, records=records,
                seconds=time.monotonic() - image_start)


def run_shard(model, processor, plan, folder, data, shard):
    if not 0 <= shard < plan["shards"]:
        raise ValueError("Bad shard number")
    folder = folder / f"shard{shard}"
    folder.mkdir(exist_ok=True)
    device = torch.cuda.get_device_name() if model.device.type == "cuda" else "CPU"
    if plan["name"] == "final" and model.device.type == "cuda" and "H200" not in device:
        raise ValueError(f"Expected H200 for the final study, got {device}")
    text = attacks.context(processor, plan["evaluation_prompt"])
    (folder / "evaluation_context.txt").write_text(text)
    for i, case in enumerate(plan["cases"]):
        params = case["params"]
        # An empty context file records that even the chat template was unused.
        no_text = case.get("vision_only") or case["method"] == "random_noise"
        prompts = [] if no_text else params.get("prompts", [params.get("prompt")])
        systems = params.get("system_prompts") or [params.get("system_prompt")]
        context = "\n\n".join(attacks.context(processor, q, s) for q in prompts for s in systems)
        if plan["name"] == "final" and (context == text) != (case["study_id"] == "A0"):
            raise ValueError("Unexpected evaluation context in " + case["study_id"])
        (folder / f"attack_context_{i}.txt").write_text(context)
    indices = range(shard, len(plan["images"]), plan["shards"])
    last_update = -float("inf")

    def progress(stage, case=0, step=0):
        nonlocal last_update
        now = time.monotonic()
        if now - last_update < 8:
            return
        last_update = now
        # Replace one tiny file per shard so readers never see half a record.
        state = dict(index=index, case=case, step=step, stage=stage)
        try:
            tmp = folder / "progress.tmp"
            tmp.write_text(json.dumps(state))
            tmp.replace(folder / "progress.txt")
        except OSError as error:
            print(f"Could not update progress: {error}", flush=True)

    for n, index in enumerate(indices, 1):
        row = plan["images"][index]
        dest = folder / f"{index}.json"
        if dest.exists():  # Only complete, atomically renamed records are reused on requeue.
            continue
        progress("clean")
        path = data / row["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected image contents at {path}")
        with Image.open(path) as handle:
            image = ImageOps.exif_transpose(handle).convert("RGB")
        result = run_image(model, processor, plan, text, image, row, folder, index, progress)
        if plan["name"] in ("apgd_convergence", "smallest_margin", "final"):
            result["input_size"] = image.size
            result["device"] = device
        result["job"] = os.getenv("SLURM_JOB_ID")
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(dest)
        print(f"{n}/{len(indices)} {row['path']} complete", flush=True)
    (folder / "complete.txt").write_text(f"{len(indices)}\n")


if __name__ == "__main__":
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    folder, data, shard = sys.argv[1:]
    plan = json.loads((Path(folder) / "plan.json").read_text())
    processor = AutoProcessor.from_pretrained(plan["model"], revision=plan["revision"])
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        plan["model"], revision=plan["revision"], dtype=torch.bfloat16,
        attn_implementation="sdpa").to("cuda").eval().requires_grad_(False)
    run_shard(model, processor, plan, Path(folder), Path(data), int(shard))
