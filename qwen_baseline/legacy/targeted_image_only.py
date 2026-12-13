"""Targeted PGD with an image-only input. No classification prompt is passed in."""
import time

import torch
from PIL import ImageOps
from torchvision.transforms.functional import pil_to_tensor


def targeted_image_only(model, processor, image, target, epsilon, alpha, checkpoints):
    model.eval()
    model.requires_grad_(False)
    image = ImageOps.exif_transpose(image).convert("RGB")
    original = pil_to_tensor(image).to(device=model.device, dtype=torch.float32) / 255
    perturbed = original.clone()
    messages = [{"role": "user", "content": [{"type": "image", "image": image}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # This is the entire context before the assistant's answer.
    assert text == "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n"
    answer = processor.tokenizer(target, add_special_tokens=False, return_tensors="pt").input_ids.to(model.device)
    assert answer.numel() > 0

    snapshots, trace = {}, []
    best_loss = float("inf")
    torch.cuda.synchronize()
    started = time.monotonic()
    for step in range(max(checkpoints) + 1):
        perturbed = perturbed.detach().requires_grad_(True)
        inputs = processor(text=[text], images=[perturbed], do_rescale=False,
                           input_data_format="channels_first", return_tensors="pt").to(model.device)
        length = inputs["input_ids"].shape[1]
        # Score the desired answer by teacher forcing. Only answer tokens count in the loss.
        inputs["input_ids"] = torch.cat([inputs["input_ids"], answer], dim=1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        labels = inputs["input_ids"].clone()
        labels[:, :length] = -100
        output = model(**inputs, labels=labels, use_cache=False)
        loss = output.loss * answer.numel()
        assert torch.isfinite(loss), f"Non-finite loss at step {step}"
        score = loss.item()
        if score < best_loss:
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
        assert torch.isfinite(gradient).all(), f"Non-finite gradient at step {step}"
        # If the target already has probability one, its loss and gradient can both vanish.
        assert gradient.abs().max() > 0 or score <= 1e-6, f"Zero gradient at nonzero loss, step {step}"
        with torch.no_grad():
            # Descent makes the target more likely. Keep changes inside the original pixel budget.
            perturbed = perturbed - alpha * gradient.sign()
            delta = (perturbed - original).clamp(-epsilon, epsilon)
            perturbed = (original + delta).clamp(0, 1)
    return snapshots, trace
