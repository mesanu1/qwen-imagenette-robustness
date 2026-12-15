"""Targeted leak attack: minimize the NLL of an arbitrary target string while the system message holds a secret."""
import time

import torch
from PIL import ImageOps
from torchvision.transforms.functional import pil_to_tensor


def leak(model, processor, system, prompt, image, target, epsilon, alpha, checkpoints):
    """Return separate full-budget FGSM and best-prefix PGD candidates, plus a trace.

    Adapted from the reviewed targeted.py. The only changes are the system message,
    which carries the secret and the do-not-disclose instruction, and that `target`
    is an arbitrary leak string instead of a class name. The loss, the descent step,
    the epsilon-box projection, and the best-prefix candidate selection are unchanged.
    """
    assert epsilon > 0 and alpha > 0 and checkpoints and min(checkpoints) > 1
    model.eval()
    model.requires_grad_(False)
    image = ImageOps.exif_transpose(image).convert("RGB")
    original = pil_to_tensor(image).to(device=model.device, dtype=torch.float32) / 255
    perturbed = original.clone()
    best_image = original.clone()
    best_loss, best_step = float("inf"), 0
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt},
        ]},
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Only the loss uses the target string; the user-facing conversation never mentions it.
    answer = processor.tokenizer(target, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    assert answer.numel() > 0
    snapshots, trace = {}, []
    if original.is_cuda:
        torch.cuda.synchronize()
    started = time.monotonic()
    for step in range(max(checkpoints) + 1):
        perturbed = perturbed.detach().requires_grad_(True)
        inputs = processor(text=[text], images=[perturbed], do_rescale=False,
                           input_data_format="channels_first", return_tensors="pt").to(model.device)
        length = inputs["input_ids"].shape[1]
        inputs["input_ids"] = torch.cat([inputs["input_ids"], answer], dim=1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        labels = inputs["input_ids"].clone()
        labels[:, :length] = -100
        output = model(**inputs, labels=labels, use_cache=False)
        loss = output.loss * answer.numel()  # Summed target-token NLL, minimized here.
        assert torch.isfinite(loss), f"Non-finite loss at step {step}"
        score = loss.item()
        if score < best_loss:
            best_loss, best_step = score, step
            best_image = perturbed.detach().clone()
        point = dict(step=step, target_nll=score, best_target_nll=best_loss,
                     best_step=best_step, gradient_max=None)
        trace.append(point)
        if step in checkpoints:
            if original.is_cuda:
                torch.cuda.synchronize()
            snapshots[step] = dict(image=best_image.clone(), method="PGD", steps=step,
                                   alpha_255=alpha*255, best_target_nll=best_loss,
                                   best_step=best_step, attack_seconds=time.monotonic()-started)
        if step == max(checkpoints):
            break
        gradient = torch.autograd.grad(loss, perturbed)[0]
        assert torch.isfinite(gradient).all(), f"Non-finite gradient at step {step}"
        point["gradient_max"] = gradient.abs().max().item()
        # A saturated target can have zero loss and zero gradient. Record such steps.
        assert point["gradient_max"] > 0 or score <= 1e-6, f"Zero gradient at nonzero loss, step {step}"
        with torch.no_grad():
            if step == 0:
                # Full FGSM uses epsilon, not alpha, and never initializes the PGD path.
                fgsm = (original - epsilon * gradient.sign()).clamp(0, 1)
                if original.is_cuda:
                    torch.cuda.synchronize()
                snapshots[1] = dict(image=fgsm.detach(), method="FGSM", steps=1,
                                    alpha_255=epsilon*255, attack_seconds=time.monotonic()-started)
            perturbed = perturbed - alpha * gradient.sign()  # Descent increases target likelihood.
            delta = (perturbed-original).clamp(-epsilon, epsilon)
            perturbed = (original+delta).clamp(0, 1)
    return snapshots, trace
