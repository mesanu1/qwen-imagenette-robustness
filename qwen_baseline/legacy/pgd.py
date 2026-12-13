import torch
from PIL import ImageOps
from torchvision.transforms.functional import pil_to_tensor


def pgd(model, processor, prompt, image, label, epsilon=4 / 255, alpha=1 / 255, steps=20):
    """Untargeted PGD, starting from the clean PIL image.

    Return the float32 RGB tensor (3, H, W) with the largest class-token
    loss encountered, on the model's device. The budget applies to original
    EXIF-corrected pixels in [0, 1], before resizing. Uses Qwen's fast processor.
    Call outside no_grad/inference_mode; leaves model weights frozen.
    """
    if epsilon < 0 or alpha <= 0 or steps < 1:
        raise ValueError("Require epsilon >= 0, alpha > 0, and steps >= 1")
    model.eval()
    model.requires_grad_(False)

    image = ImageOps.exif_transpose(image).convert("RGB")
    original = pil_to_tensor(image).to(device=model.device, dtype=torch.float32) / 255
    perturbed = original.clone()
    best_image = original.clone()
    best_loss = -float("inf")

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ],
    }]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    answer = processor.tokenizer(
        label, add_special_tokens=False, return_tensors="pt",
    ).input_ids.to(model.device)
    if answer.numel() == 0:
        raise ValueError("label must contain at least one token")

    # Evaluate the starting image and every update, including the final one.
    for step in range(steps + 1):
        # Start a fresh graph; do not backpropagate through previous PGD steps.
        perturbed = perturbed.detach().requires_grad_(True)
        inputs = processor(
            text=[text], images=[perturbed], do_rescale=False,
            input_data_format="channels_first", return_tensors="pt",
        ).to(model.device)

        # Same teacher-forced, answer-only loss as our FGSM implementation.
        prompt_length = inputs["input_ids"].shape[1]
        inputs["input_ids"] = torch.cat([inputs["input_ids"], answer], dim=1)
        inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        labels = inputs["input_ids"].clone()
        labels[:, :prompt_length] = -100
        output = model(**inputs, labels=labels, use_cache=False)
        loss = output.loss * answer.numel()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")

        # A later step can undo progress, so keep the largest-loss image seen.
        score = loss.item()
        if score > best_loss:
            best_loss = score
            best_image = perturbed.detach().clone()

        if step == steps:
            break  # The final update has been scored; do not take an extra step.

        gradient = torch.autograd.grad(loss, perturbed)[0]
        if not torch.isfinite(gradient).all() or gradient.abs().max() == 0:
            raise RuntimeError(f"Zero or non-finite image gradient at step {step}")

        with torch.no_grad():
            # Take a small step to increase the correct-label loss.
            perturbed = perturbed + alpha * gradient.sign()
            # Project back around the ORIGINAL image, not the previous iterate.
            delta = (perturbed - original).clamp(-epsilon, epsilon)
            perturbed = (original + delta).clamp(0, 1)

    return best_image
