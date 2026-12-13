import time

import torch
from PIL import ImageOps
from torchvision.transforms.functional import pil_to_tensor


def pgd_image_only(model, processor, image, label, epsilon, alpha,
              checkpoints, seed=None, save_gradient=False):
    """PGD against image-only context; evaluation later restores the task prompt.

    Apart from the message, this is the existing pgd_trace update unchanged.
    The true class is used as teacher-forced answer tokens, never as user text.
    """
    model.eval()
    model.requires_grad_(False)
    image = ImageOps.exif_transpose(image).convert("RGB")
    original = pil_to_tensor(image).to(device=model.device, dtype=torch.float32) / 255
    perturbed = original.clone()
    if seed is not None:
        generator = torch.Generator(device=model.device).manual_seed(seed)
        noise = torch.empty_like(original).uniform_(-epsilon, epsilon, generator=generator)
        perturbed = (original + noise).clamp(0, 1)
    best_image = original.clone()
    best_loss = -float("inf")
    best_step = 0
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    answer = processor.tokenizer(label, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    assert answer.numel() > 0
    snapshots, trace = {}, []
    initial_gradient = None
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
        loss = output.loss * answer.numel()
        assert torch.isfinite(loss), f"Non-finite loss at step {step}"
        score = loss.item()
        if score > best_loss:
            best_loss, best_step = score, step
            best_image = perturbed.detach().clone()
        trace.append(dict(step=step, loss=score, best_loss=best_loss, best_step=best_step))
        if step in checkpoints:
            torch.cuda.synchronize()
            snapshots[step] = dict(image=best_image.clone(), best_loss=best_loss,
                                   best_step=best_step, attack_seconds=time.monotonic() - started)
        if step == max(checkpoints):
            break
        gradient = torch.autograd.grad(loss, perturbed)[0]
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0, f"Invalid gradient at step {step}"
        if step == 0 and save_gradient:
            initial_gradient = gradient.detach().cpu()
        with torch.no_grad():
            perturbed = perturbed + alpha * gradient.sign()
            delta = (perturbed - original).clamp(-epsilon, epsilon)
            perturbed = (original + delta).clamp(0, 1)
    return snapshots, trace, initial_gradient
