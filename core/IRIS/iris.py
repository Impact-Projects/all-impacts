import torch
import torch.nn.functional as F


def compute_rvg(model, input_ids, pixel_values, response_ids, image_token_id=32000):
    full_ids = torch.cat([input_ids, response_ids], dim=-1)
    prompt_len = input_ids.shape[-1]
    image_positions = (full_ids == image_token_id).nonzero(as_tuple=True)
    is_image_token = full_ids == image_token_id

    with torch.inference_mode():
        outputs = model(
            full_ids,
            pixel_values=pixel_values,
            output_attentions=True,
        )

    logits = outputs.logits[0]
    attentions = outputs.attentions

    num_layers = len(attentions)
    num_heads = attentions[0].shape[1]
    device = logits.device

    visual_attn_mask = is_image_token.float().to(device)
    visual_attn_mask = visual_attn_mask / visual_attn_mask.sum(dim=-1, keepdim=True).clamp(min=1)

    weighted_log_probs = []
    for i in range(response_ids.shape[-1]):
        pos = prompt_len + i - 1
        if pos < 0:
            continue
        logits_at_pos = logits[pos]
        log_probs = F.log_softmax(logits_at_pos, dim=-1)
        token_log_prob = log_probs[response_ids[0, i]].item()

        attn_to_visual = 0.0
        for layer_attn in attentions:
            layer_attn = layer_attn[0]
            attn_to_visual += (layer_attn[:, pos, :] * visual_attn_mask).sum(dim=-1).mean().item()
        avg_visual_attn = attn_to_visual / num_layers

        weighted_log_probs.append(token_log_prob * avg_visual_attn)

    if len(weighted_log_probs) == 0:
        return 0.0

    return sum(weighted_log_probs) / len(weighted_log_probs)


def dpo_loss(chosen_logps, rejected_logps, beta=0.1):
    return -torch.log(torch.sigmoid(beta * (chosen_logps - rejected_logps)))


def cvp_loss(chosen_logps, rejected_logps, margin=0.5):
    return torch.relu(margin - (chosen_logps - rejected_logps))


def total_loss(chosen_logps, rejected_logps, lambda_cvp=0.1):
    return dpo_loss(chosen_logps, rejected_logps) + lambda_cvp * cvp_loss(chosen_logps, rejected_logps)
