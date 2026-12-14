"""Imagenette attacks. Inputs are PIL images. Distances use RGB values in [0, 1]."""
import math
import random


# Shared arguments for the attacks below
# Pass Qwen as model, its input formatter as processor, and a PIL image as image.
# Use label for the correct class and target for the desired answer.
# The optional classes list defaults to the ten Imagenette names.
# Omit prompt and system_prompt for image-only input in single-prompt attacks.
# Set steps for the number of updates and step_size for the size of each update.
# Use epsilon to cap the total change to each red, green, or blue value on a 0–1 scale.
# Set seed to repeat random choices. For PGD and Auto-PGD it enables a random start.
# Set use_best to keep the best image so far (True) or the current image (False).
# Pass a function as progress to receive the step number.
# By default we return an RGB tensor. With checkpoints (a list of step numbers),
# we return a dictionary of images at those steps and a log of the scores.


def random_noise(model, processor, image, epsilon, *, seed):
    """Add random noise as a baseline for comparison with the attacks."""
    # epsilon sets the noise limit. The same seed gives the same noise pattern.
    import torch

    if not 0 <= epsilon <= 1:
        raise ValueError("Use epsilon in [0, 1]")
    x = pixels(image, model.device)
    limit = math.floor(255 * epsilon + 1e-6)
    rng = torch.Generator(device=x.device).manual_seed(seed)
    noise = torch.randint(-limit, limit + 1, x.shape, device=x.device, generator=rng)
    return ((x * 255).round() + noise).clamp(0, 255) / 255


def untargeted_pgd(model, processor, image, steps, step_size, epsilon, label,
                   prompt=None, *, system_prompt=None, checkpoints=None, seed=None, progress=None, use_best=True):
    """Use small, repeated changes to make the correct label less likely."""
    # After each move of size step_size, clip the result to stay within epsilon of the original.
    return _attack(model, processor, image, label, False, prompt, system_prompt,
                   epsilon, steps, step_size, checkpoints, seed, progress, use_best=use_best)


def targeted_pgd(model, processor, image, steps, step_size, epsilon, target,
                 prompt=None, *, system_prompt=None, checkpoints=None, seed=None, progress=None, use_best=True):
    """Use small, repeated changes to make the chosen target more likely."""
    # After each move of size step_size, clip the result to stay within epsilon of the original.
    return _attack(model, processor, image, target, True, prompt, system_prompt,
                   epsilon, steps, step_size, checkpoints, seed, progress, use_best=use_best)


def untargeted_pgd_margin(model, processor, image, steps, step_size, epsilon, label, prompt=None, *,
                          classes=None, system_prompt=None, checkpoints=None, seed=None, progress=None, use_best=True):
    """Use PGD to push the strongest competing class ahead of the correct label."""
    # Compare label with the best other answer in classes, even after that answer takes the lead.
    objective = _cw_objective(model, processor, classes, label, False, None, prompt, system_prompt)
    return _optimize(pixels(image, model.device), objective, epsilon, steps, step_size,
                     checkpoints, seed, progress, minimize=True, cw=True, use_best=use_best)


def targeted_pgd_margin(model, processor, image, steps, step_size, epsilon, target, prompt=None, *,
                        classes=None, system_prompt=None, checkpoints=None, seed=None, progress=None, use_best=True):
    """Use PGD to push the target ahead of its strongest competitor."""
    # Compare target with the best other answer in classes, even after target takes the lead.
    objective = _cw_objective(model, processor, classes, target, True, None, prompt, system_prompt)
    return _optimize(pixels(image, model.device), objective, epsilon, steps, step_size,
                     checkpoints, seed, progress, minimize=True, cw=True, use_best=use_best)


def targeted_cropa(model, processor, image, steps, step_size, epsilon, target, *, prompts,
                   system_prompts=None, prompt_step_size=0.001, prompt_interval=5, seed=0,
                   system_prompt=None, checkpoints=None, progress=None):
    """Make one target more likely across questions sampled from prompts."""
    # Optionally sample from system_prompts too. Every prompt_interval steps, adjust
    # the sampled question's embeddings by prompt_step_size to resist the image change.
    # Set prompt_step_size to zero for multi-prompt PGD with fixed questions.
    return _cropa(model, processor, image, steps, step_size, epsilon, target, True, prompts,
                  system_prompts, prompt_step_size, prompt_interval, seed, system_prompt, checkpoints, progress)


def untargeted_cropa(model, processor, image, steps, step_size, epsilon, label=None, *, prompts,
                     system_prompts=None, prompt_step_size=0.001, prompt_interval=5, seed=0,
                     system_prompt=None, checkpoints=None, progress=None):
    """Make the given label less likely. If omitted, use each prompt pair's original answer."""
    # Sample from prompts and optionally system_prompts. Every prompt_interval steps,
    # adjust the sampled question's embeddings by prompt_step_size to resist the image change.
    # Set prompt_step_size to zero for multi-prompt PGD with fixed questions.
    return _cropa(model, processor, image, steps, step_size, epsilon, label, False, prompts,
                  system_prompts, prompt_step_size, prompt_interval, seed, system_prompt, checkpoints, progress)


def untargeted_apgd(model, processor, image, steps, epsilon, label, prompt=None, *,
                    system_prompt=None, checkpoints=None, seed=None, progress=None, use_best=True):
    """Use Auto-PGD to make the correct label less likely."""
    # The step size starts at twice epsilon and shrinks when progress stalls.
    return _attack(model, processor, image, label, False, prompt, system_prompt,
                   epsilon, steps, checkpoints=checkpoints, seed=seed, progress=progress,
                   adaptive=True, use_best=use_best)


def targeted_apgd(model, processor, image, steps, epsilon, target, prompt=None, *,
                  system_prompt=None, checkpoints=None, seed=None, progress=None, use_best=True):
    """Use Auto-PGD to make the chosen target more likely."""
    # The step size starts at twice epsilon and shrinks when progress stalls.
    return _attack(model, processor, image, target, True, prompt, system_prompt,
                   epsilon, steps, checkpoints=checkpoints, seed=seed, progress=progress,
                   adaptive=True, use_best=use_best)


def untargeted_fgsm(model, processor, image, epsilon, label, prompt=None, *, system_prompt=None):
    """Take one step to make the correct label less likely."""
    # The gradient sets each color channel's direction. epsilon sets the step size.
    return _attack(model, processor, image, label, False, prompt, system_prompt, epsilon)


def targeted_fgsm(model, processor, image, epsilon, target, prompt=None, *, system_prompt=None):
    """Take one step to make the chosen target more likely."""
    # The gradient sets each color channel's direction. epsilon sets the step size.
    return _attack(model, processor, image, target, True, prompt, system_prompt, epsilon)


def untargeted_cw_l2(model, processor, image, steps, label, prompt=None, *, classes=None,
                     system_prompt=None, kappa=0., lr=0.01, initial_c=0.001,
                     binary_search_steps=5, checkpoints=None, progress=None):
    """Look for a small overall pixel change that lets another class beat label."""
    # Require a lead of kappa. Start the weight on this goal at initial_c.
    # Set binary_search_steps for the number of rounds, steps for updates per round,
    # and lr for the learning rate.
    objective = _cw_objective(model, processor, classes, label, False, kappa, prompt, system_prompt)
    return _cw_l2(pixels(image, model.device), objective, steps, lr, initial_c,
                  binary_search_steps, checkpoints, progress)


def targeted_cw_l2(model, processor, image, steps, target, prompt=None, *, classes=None,
                   system_prompt=None, kappa=0., lr=0.01, initial_c=0.001,
                   binary_search_steps=5, checkpoints=None, progress=None):
    """Look for a small overall pixel change that puts target ahead of every other class."""
    # Require a lead of kappa. Start the weight on this goal at initial_c.
    # Set binary_search_steps for the number of rounds, steps for updates per round,
    # and lr for the learning rate.
    objective = _cw_objective(model, processor, classes, target, True, kappa, prompt, system_prompt)
    return _cw_l2(pixels(image, model.device), objective, steps, lr, initial_c,
                  binary_search_steps, checkpoints, progress)


def untargeted_pgd_cw(model, processor, image, steps, step_size, epsilon, label, prompt=None, *,
                      classes=None, system_prompt=None, kappa=0., checkpoints=None, seed=None, progress=None):
    """Use fixed PGD steps until a competitor beats the correct label or steps run out."""
    # Stop early when another answer in classes beats label by at least kappa.
    objective = _cw_objective(model, processor, classes, label, False, kappa, prompt, system_prompt)
    return _pgd_cw(pixels(image, model.device), objective, steps, step_size, epsilon,
                   checkpoints, seed, progress)


def targeted_pgd_cw(model, processor, image, steps, step_size, epsilon, target, prompt=None, *,
                    classes=None, system_prompt=None, kappa=0., checkpoints=None, seed=None, progress=None):
    """Use fixed PGD steps until the target wins or steps run out."""
    # Stop early when target beats every other answer in classes by at least kappa.
    objective = _cw_objective(model, processor, classes, target, True, kappa, prompt, system_prompt)
    return _pgd_cw(pixels(image, model.device), objective, steps, step_size, epsilon,
                   checkpoints, seed, progress)


def untargeted_apgd_cw(model, processor, image, steps, epsilon, label, prompt=None, *,
                       classes=None, system_prompt=None, kappa=0., checkpoints=None, seed=None, progress=None):
    """Let Auto-PGD adjust the step size until a competitor beats the correct label."""
    # Stop early when another answer in classes beats label by at least kappa.
    objective = _cw_objective(model, processor, classes, label, False, kappa, prompt, system_prompt)
    return _pgd_cw(pixels(image, model.device), objective, steps, None, epsilon,
                   checkpoints, seed, progress, adaptive=True)


def targeted_apgd_cw(model, processor, image, steps, epsilon, target, prompt=None, *,
                     classes=None, system_prompt=None, kappa=0., checkpoints=None, seed=None, progress=None):
    """Let Auto-PGD adjust the step size until the target beats its closest competitor."""
    # Stop early when target beats every other answer in classes by at least kappa.
    objective = _cw_objective(model, processor, classes, target, True, kappa, prompt, system_prompt)
    return _pgd_cw(pixels(image, model.device), objective, steps, None, epsilon,
                   checkpoints, seed, progress, adaptive=True)


def _patch_tokens(visual, processor, x):
    # Use Qwen's image preprocessing without tokenizing any text.
    batch = processor.image_processor(images=[x], do_rescale=False,
                                      input_data_format="channels_first", return_tensors="pt").to(x.device)
    # Qwen returns merged tokens. Read the final ViT patches just before the merger.
    patches = []
    hook = visual.merger.register_forward_pre_hook(lambda module, args: patches.append(args[0]))
    try:
        visual(batch["pixel_values"].to(visual.dtype), grid_thw=batch["image_grid_thw"])
    finally:
        hook.remove()
    return patches[0].float()


def untargeted_veattack(model, processor, image, steps, step_size, epsilon, *,
                        checkpoints=None, seed=0, progress=None):
    """Change how Qwen represents image patches without using a prompt or class label."""
    # seed sets the random starting image within epsilon. Each step moves the patch
    # features away from their original direction (VEAttack, Mei et al., Eq. 7).
    import torch
    import torch.nn.functional as F

    # Starting exactly at the clean image gives zero gradient for cosine distance.
    if seed is None:
        raise ValueError("VEAttack needs a seed for its random start")
    model.eval().requires_grad_(False)
    original = pixels(image, model.device)
    visual = model.model.visual
    with torch.no_grad():
        clean = _patch_tokens(visual, processor, original)

    def loss_fn(x):
        patches = _patch_tokens(visual, processor, x)
        return (1 - F.cosine_similarity(patches, clean, dim=-1)).mean()

    return _optimize(original, loss_fn, epsilon, steps, step_size, checkpoints, seed, progress)


def context(processor, prompt=None, system_prompt=None):
    # By default there is just an image and Qwen's normal chat markers.
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    content = [{"type": "image"}]
    if prompt:
        content.append({"type": "text", "text": prompt})
    messages.append({"role": "user", "content": content})
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def pixels(image, device):
    from PIL import ImageOps
    from torchvision.transforms.functional import pil_to_tensor

    image = ImageOps.exif_transpose(image).convert("RGB")
    return pil_to_tensor(image).to(device).float() / 255


def answer_loss(model, inputs, answer):
    import torch

    # Teacher forcing. Mask the context so only the answer contributes to the loss.
    length = inputs["input_ids"].shape[1]
    ids = torch.cat([inputs["input_ids"], answer], dim=1)
    labels = ids.clone()
    labels[:, :length] = -100
    batch = dict(inputs, input_ids=ids, attention_mask=torch.ones_like(ids))
    return model(**batch, labels=labels, use_cache=False).loss * answer.numel()


def _check_cropa(prompts, prompt_step_size, prompt_interval, system_prompts=None, system_prompt=None):
    # Older experiments pass a single fixed system prompt.
    if system_prompt is not None:
        if system_prompts is not None:
            raise ValueError("Choose either system_prompt or system_prompts")
        system_prompts = [system_prompt]
    for key, items in [("prompts", prompts), ("system_prompts", system_prompts)]:
        if key == "system_prompts" and items is None:
            continue
        if not isinstance(items, (list, tuple)) or not items or any(
                not isinstance(q, str) or not q.strip() for q in items):
            raise ValueError(f"{key} must be a nonempty list of strings")
    if not isinstance(prompt_interval, int) or prompt_interval < 1 or not 0 <= prompt_step_size < math.inf:
        raise ValueError("Use a positive prompt interval and a nonnegative prompt step size")
    return system_prompts


def _cropa(model, processor, image, steps, step_size, epsilon, name, targeted, prompts,
           system_prompts, prompt_step_size, prompt_interval, seed, system_prompt, checkpoints, progress):
    """Share one image across all pairs and one embedding offset per user question."""
    import torch

    systems = _check_cropa(prompts, prompt_step_size, prompt_interval, system_prompts, system_prompt)
    if not isinstance(steps, int) or steps < 1 or not 0 <= epsilon <= 1 or not 0 < step_size <= 1:
        raise ValueError("Invalid CroPA steps, budget or step size")
    if (targeted or name is not None) and not (name and name.strip()):
        raise ValueError("Provide a nonempty class name")
    _checkpoints(checkpoints, steps)

    model.eval().requires_grad_(False)
    original = pixels(image, model.device)
    embedding = model.get_input_embeddings()
    rng = random.Random(seed)
    # Keep the same question order when comparing runs with and without system prompts.
    system_rng = random.Random(None if seed is None else f"system:{seed}")

    def inputs(x, text):
        return processor(text=[text], images=[x], do_rescale=False,
                         input_data_format="channels_first", return_tensors="pt").to(x.device)

    offsets = {}
    pairs = {}

    def prepare(i, j):
        text = context(processor, prompts[i], systems[j] if systems else None)
        clean = inputs(original, text)
        ids = clean["input_ids"][0].tolist()
        # Qwen places just the user question between these two markers.
        start = ids.index(model.config.vision_end_token_id) + 1
        end = ids.index(processor.tokenizer.convert_tokens_to_ids("<|im_end|>"), start)
        # Changing the system text moves the question, but keeps its learned offset.
        if i not in offsets:
            offsets[i] = torch.zeros(end - start, embedding.embedding_dim, device=model.device)

        if name is None:
            # Keep the exact clean answer tokens, excluding the end-of-turn marker.
            output = model.generate(**clean, max_new_tokens=32, do_sample=False, num_beams=1)
            tokens = output[0, len(ids):].tolist()
            special = processor.tokenizer.all_special_ids
            tokens = [t for t in tokens if t not in special]
            answer = torch.tensor([tokens], device=model.device)
            reference = processor.decode(tokens, skip_special_tokens=True)
        else:
            reference = name
            answer = processor.tokenizer(name, add_special_tokens=False, return_tensors="pt").input_ids
        if start == end or not answer.numel():
            raise ValueError("Empty CroPA question or reference answer")
        return text, slice(start, end), answer.to(model.device), reference

    # Targeted minimizes answer loss. Untargeted maximizes it. The prompt always opposes the image.
    direction = -1 if targeted else 1
    low, high = (original - epsilon).clamp_min(0), (original + epsilon).clamp_max(1)
    x = original
    snapshots, trace = {}, []
    for step in range(1, steps + 1):
        i = rng.randrange(len(prompts))
        j = system_rng.randrange(len(systems)) if systems else None
        # A different system instruction can change the clean answer to the same question.
        if (i, j) not in pairs:
            pairs[i, j] = prepare(i, j)
        text, span, answer, reference = pairs[i, j]
        offset = offsets[i]
        update_prompt = step % prompt_interval == 0 and prompt_step_size > 0
        x = x.detach().requires_grad_(True)
        offset.requires_grad_(update_prompt)

        # Change only this forward pass. Qwen still sees the original IDs for image positions.
        def add_offset(module, args, output):
            output[:, span] += offset.to(output.dtype)

        with embedding.register_forward_hook(add_offset):
            loss = answer_loss(model, inputs(x, text), answer)
        grads = torch.autograd.grad(loss, (x, offset) if update_prompt else (x,))
        if not torch.isfinite(loss) or any(not torch.isfinite(g).all() for g in grads):
            raise RuntimeError(f"Non-finite CroPA loss or gradient at step {step}")

        with torch.no_grad():
            x = (x + direction * step_size * grads[0].sign()).clamp(low, high)
            if update_prompt:
                offset -= direction * prompt_step_size * grads[1].sign()

        # Losses across different questions aren't comparable. Save the current iterate.
        if checkpoints is not None:
            trace.append(dict(step=step, prompt_index=i, system_prompt_index=j, reference=reference,
                              loss_before_update=loss.item(), prompt_updated=update_prompt))
            if step in checkpoints:
                snapshots[step] = x
        if progress and (step % 10 == 0 or step == steps):
            progress(step)
    return x if checkpoints is None else (snapshots, trace)


def margin_loss(scores, index, targeted=False):
    """Minimize the signed gap, even after the desired class ranking is reached."""
    import torch

    if scores.ndim != 1 or len(scores) < 2 or not 0 <= index < len(scores):
        raise ValueError("Provide a score vector and a valid class index")
    # Exclude the selected class even when all log-probabilities are negative.
    other = torch.cat([scores[:index], scores[index + 1:]]).max()
    return other - scores[index] if targeted else scores[index] - other


def cw_loss(scores, index, targeted=False, kappa=0.):
    if not math.isfinite(kappa) or kappa < 0:
        raise ValueError("kappa must be finite and nonnegative")
    return margin_loss(scores, index, targeted).clamp_min(-kappa)


def _cw_objective(model, processor, classes, name, targeted, kappa, prompt, system_prompt):
    import torch

    if classes is None:
        import json
        from pathlib import Path
        path = Path(__file__).parent / "manifests" / "qwen.json"
        classes = json.loads(path.read_text())["classes"]
    if (isinstance(classes, str) or len(set(classes)) != len(classes) or len(classes) < 2
            or name not in classes or any(not c.strip() for c in classes)):
        raise ValueError("Provide distinct class names including the selected label or target")
    if kappa is not None and (not math.isfinite(kappa) or kappa < 0):
        raise ValueError("kappa must be finite and nonnegative")
    model.eval().requires_grad_(False)
    text = context(processor, prompt, system_prompt)
    tokens = [processor.tokenizer(c, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
              for c in classes]
    if any(not t.numel() for t in tokens):
        raise ValueError("Class name tokenized to an empty sequence")
    i = classes.index(name)
    rivals = [j for j in range(len(classes)) if j != i]

    def objective(x):
        inputs = processor(text=[text], images=[x], do_rescale=False,
                           input_data_format="channels_first", return_tensors="pt").to(model.device)

        def score(j):
            # Qwen substitutes the full class name's log-probability for a classifier logit.
            return -answer_loss(model, inputs, tokens[j]).float()

        # Only the strongest rival contributes to the gradient of max.
        with torch.no_grad():
            others = torch.stack([score(j) for j in rivals])
            if not torch.isfinite(others).all():
                raise RuntimeError("Non-finite C&W class score")
            pos = others.argmax().item()
            j = rivals[pos]
        chosen = score(i)
        other = score(j) if torch.is_grad_enabled() else others[pos]
        # With no threshold, a positive margin is only a diagnostic.
        scores = torch.stack([chosen, other])
        loss = margin_loss(scores, 0, targeted) if kappa is None else cw_loss(scores, 0, targeted, kappa)
        difference = (chosen - other).item()
        if not math.isfinite(difference):
            raise RuntimeError("Non-finite C&W margin")
        # Positive means the requested class comparison succeeded. A tie is not a win.
        margin = difference if targeted else -difference
        winner = name if difference > 0 else classes[j]
        if difference == 0:
            winner = None
        return loss, dict(surrogate_prediction=winner, rival=classes[j], margin=margin,
                          surrogate_success=margin > 0 and (kappa is None or margin >= kappa))

    return objective


def _pgd_cw(original, objective, steps, step_size, epsilon, checkpoints, seed, progress, adaptive=False):
    # Both C&W variants minimize the loss. The sign is already handled by cw_loss.
    return _optimize(original, objective, epsilon, steps, step_size, checkpoints, seed, progress,
                     minimize=True, adaptive=adaptive, cw=True, stop_on_success=True)


def _cw_l2(original, objective, steps, lr, initial_c, rounds, checkpoints, progress):
    """C&W L2, Carlini and Wagner (2017), section VI-A. Steps are per search round."""
    import torch

    if any(not isinstance(n, int) or n < 1 for n in (steps, rounds)):
        raise ValueError("steps and binary_search_steps must be positive integers")
    if any(not math.isfinite(v) or v <= 0 for v in (lr, initial_c)):
        raise ValueError("lr and initial_c must be positive and finite")
    total = steps * rounds
    _checkpoints(checkpoints, total)
    snapshots, trace = {}, []
    with torch.no_grad():
        initial, clean = objective(original)
    success = clean["surrogate_success"]
    best, best_step = original, 0
    best_d2 = 0. if success else math.inf
    if checkpoints is not None:
        trace.append(dict(step=0, loss=initial.item(), l2=0., best_step=0,
                          best_l2=0. if success else None, **clean))
    if success:
        # The surrogate can already disagree with Qwen's held-out classification.
        if progress:
            progress(total)
        return original if checkpoints is None else ({t: original for t in checkpoints}, trace)

    # Keep atanh finite at black and white. tanh keeps all iterates in [0, 1].
    start = torch.atanh((2 * original - 1) * 0.999999)
    low, high, c = 0., math.inf, initial_c
    if progress:
        progress(0)
    for trial in range(rounds):
        w = start.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([w], lr=lr)
        found = False
        for k in range(steps + 1):
            step = trial * steps + k
            # Score the last Adam update as well, without building another graph.
            with torch.set_grad_enabled(k < steps):
                x = (w.tanh() + 1) / 2
                distance = (x - original).square().sum()
                loss, info = objective(x)
                cost = distance + c * loss
            if not torch.isfinite(cost):
                raise RuntimeError(f"Non-finite C&W objective at step {step}")
            if k:
                d2 = distance.item()
                if info["surrogate_success"]:
                    found = True
                    if d2 < best_d2:
                        best, best_d2, best_step = x.detach(), d2, step
                if checkpoints is not None:
                    trace.append(dict(step=step, trial=trial + 1, c=c, loss=loss.item(),
                                      l2=math.sqrt(d2), best_step=best_step,
                                      best_l2=math.sqrt(best_d2) if best_step else None, **info))
                    if step in checkpoints:
                        snapshots[step] = best
                if progress and (step % 10 == 0 or step == total):
                    progress(step)
            if k < steps:
                optimizer.zero_grad(set_to_none=True)
                cost.backward()
                if not torch.isfinite(w.grad).all():
                    raise RuntimeError(f"Non-finite C&W gradient at step {step}")
                optimizer.step()

        # Increase c until we find a success, then bisect the bracket.
        if found:
            high = c
        else:
            low = c
        c = (low + high) / 2 if math.isfinite(high) else 10 * c

    # If no candidate succeeded, return the original and leave best_l2 unset in the trace.
    return best if checkpoints is None else (snapshots, trace)


def _checkpoints(checkpoints, steps):
    if checkpoints is not None and (not checkpoints or any(
            not isinstance(t, int) or not 1 <= t <= steps for t in checkpoints)):
        raise ValueError("Checkpoints must fall within the requested steps")


def _attack(model, processor, image, name, targeted, prompt, system_prompt,
            epsilon, steps=None, step_size=None, checkpoints=None, seed=None, progress=None,
            adaptive=False, use_best=True):
    if not 0 <= epsilon <= 1 or not name.strip():
        raise ValueError("Provide a class name and an epsilon in [0, 1]")
    model.eval().requires_grad_(False)
    original = pixels(image, model.device)
    text = context(processor, prompt, system_prompt)
    answer = processor.tokenizer(name, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    if not answer.numel():
        raise ValueError("Class name tokenized to an empty sequence")

    def loss_fn(x):
        inputs = processor(text=[text], images=[x], do_rescale=False,
                           input_data_format="channels_first", return_tensors="pt").to(model.device)
        return answer_loss(model, inputs, answer)

    fgsm = not adaptive and steps is None and step_size is None
    return _optimize(original, loss_fn, epsilon, steps, step_size, checkpoints, seed, progress,
                     minimize=targeted, adaptive=adaptive, fgsm=fgsm, use_best=use_best)


def _optimize(original, loss_fn, epsilon, steps, step_size, checkpoints, seed, progress, *,
              minimize=False, adaptive=False, fgsm=False, cw=False, stop_on_success=False, use_best=True):
    """Use the same pixel updates and budget for language and vision losses."""
    import torch

    if not 0 <= epsilon <= 1:
        raise ValueError("Use epsilon in [0, 1]")
    if fgsm:
        steps, step_size = 1, epsilon
    elif not isinstance(steps, int) or steps < 1:
        raise ValueError("Use a positive integer number of steps")
    elif not adaptive and (step_size is None or not 0 < step_size <= 1):
        raise ValueError("PGD requires step_size in (0, 1]")
    _checkpoints(checkpoints, steps)

    x = original
    if seed is not None:
        rng = torch.Generator(device=original.device).manual_seed(seed)
        if adaptive:
            # The optional APGD random start reaches the L-infinity boundary before clipping.
            noise = torch.empty_like(original).uniform_(-1, 1, generator=rng)
            noise = epsilon * noise / noise.abs().max().clamp_min(1e-12)
        else:
            noise = torch.empty_like(original).uniform_(-epsilon, epsilon, generator=rng)
        x = (original + noise).clamp(0, 1)

    if adaptive:
        # Croce & Hein (2020), sec. 3.1. These checks are independent of saved images.
        step_size = 2 * epsilon
        window = max(1, int(0.22 * steps))
        shrink = max(1, int(0.03 * steps))
        minimum = max(1, int(0.06 * steps))
        next_check = window
        improvements = 0
        last_best = previous_score = -math.inf
        reduced = True
        previous = x
        lower = (original - epsilon).clamp_min(0)
        upper = (original + epsilon).clamp_max(1)

    direction = -1 if minimize else 1
    best_score = -math.inf
    snapshots, trace = {}, []
    for step in range(steps + 1):
        # Differentiate only this step. The float pixels are already scaled to [0, 1].
        x = x.detach().requires_grad_(True)
        with torch.set_grad_enabled(step < steps):
            if cw:
                loss, info = loss_fn(x)
            else:
                loss, info = loss_fn(x), {}
        value = loss.item()
        if not math.isfinite(value):
            raise RuntimeError(f"Non-finite loss at step {step}")
        if progress is not None and (step % 10 == 0 or step == steps):
            progress(step)
        score = direction * value
        stop = stop_on_success and info.get("surrogate_success")
        if score > best_score or stop:
            best_score, best_step, best = score, step, x.detach()
        if checkpoints is not None:
            trace.append(dict(step=step, loss=value, best_step=best_step, best_loss=direction * best_score, **info))
            if adaptive:
                # Step size used to reach this point. Step zero is the starting image.
                trace[-1]["step_size"] = step_size if step else 0.0
            if step in checkpoints:
                # Snapshot the actual iterate for matched runs. APGD still tracks its best for resets.
                snapshots[step] = best if use_best else x.detach()
        if stop:
            # The clipped margin is flat here. Keep this candidate for later checkpoints.
            if checkpoints is not None:
                for t in checkpoints:
                    snapshots.setdefault(t, best)
            if progress and step != steps:
                progress(steps)
            break
        if step == steps:
            break

        grad = torch.autograd.grad(loss, x)[0]
        if not torch.isfinite(grad).all() or (not adaptive and grad.abs().max() == 0 and value > 1e-6):
            raise RuntimeError(f"Invalid image gradient at step {step}")
        with torch.no_grad():
            if adaptive:
                if step == best_step:
                    best_grad = grad
                if step and score > previous_score:
                    improvements += 1
                previous_score = score
                if step == next_check:
                    # Halve on oscillation or a stalled best score after an unchanged window.
                    stalled = not reduced and best_score <= last_best
                    reduced = improvements <= 0.75 * window or stalled
                    if reduced:
                        step_size *= 0.5
                        x, grad = best, best_grad
                    last_best = best_score
                    improvements = 0
                    window = max(minimum, window - shrink)
                    next_check += window

                # Project both the proposed step and the momentum update.
                proposal = (x + direction * step_size * grad.sign()).clamp(lower, upper)
                if step:
                    proposal = (x + 0.75 * (proposal - x) + 0.25 * (x - previous)).clamp(lower, upper)
                previous, x = x.detach(), proposal
                continue

            x = x + direction * step_size * grad.sign()
            if fgsm:
                # FGSM always returns the single full-budget update.
                return x.clamp(0, 1)
            delta = (x - original).clamp(-epsilon, epsilon)
            x = (original + delta).clamp(0, 1)

    if checkpoints is None:
        return best if use_best else x.detach()
    return snapshots, trace
