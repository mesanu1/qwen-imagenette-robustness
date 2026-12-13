import torch
from PIL import ImageOps
from torchvision.transforms.functional import pil_to_tensor


def fgsm(model, processor, prompt, image, label, epsilon=4 / 255):
    """Untargeted FGSM for one PIL image and its correct class name.

    Returns a detached float32 RGB tensor (3, H, W) in [0, 1], on the
    model's device. H and W follow EXIF correction. The budget applies
    before resizing. Call outside torch.no_grad()/torch.inference_mode().
    Requires our Qwen fast image processor; leaves model weights frozen.
    """
    if epsilon < 0:
        raise ValueError("epsilon must be nonnegative")
    model.eval()
    model.requires_grad_(False)

    image = ImageOps.exif_transpose(image).convert("RGB")
    x = pil_to_tensor(image).to(device=model.device, dtype=torch.float32) / 255
    x.requires_grad_(True)  # Differentiate with respect to pixels, not weights.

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
    # Send the float tensor through the processor to preserve its gradient.
    # x is already in [0, 1], so do not divide by 255 a second time.
    inputs = processor(
        text=[text], images=[x], do_rescale=False,
        input_data_format="channels_first", return_tensors="pt",
    ).to(model.device)

    # Teacher forcing: append the correct class's tokens to the prompt.
    answer = processor.tokenizer(
        label, add_special_tokens=False, return_tensors="pt",
    ).input_ids.to(model.device)
    if answer.numel() == 0:
        raise ValueError("label must contain at least one token")
    prompt_length = inputs["input_ids"].shape[1]
    inputs["input_ids"] = torch.cat([inputs["input_ids"], answer], dim=1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])

    # -100 excludes prompt tokens from the loss. Qwen shifts the targets
    # internally so each class token is predicted from preceding tokens.
    labels = inputs["input_ids"].clone()
    labels[:, :prompt_length] = -100
    output = model(**inputs, labels=labels, use_cache=False)
    loss = output.loss * answer.numel()  # Convert mean token NLL to a sum.
    gradient = torch.autograd.grad(loss, x)[0]
    if not torch.isfinite(gradient).all() or gradient.abs().max() == 0:
        raise RuntimeError("Image gradient is zero or non-finite; inspect the pipeline")

    # FGSM: one step that increases the correct-label loss, then valid RGB clipping.
    perturbed = (x + epsilon * gradient.sign()).clamp(0, 1)
    return perturbed.detach()
