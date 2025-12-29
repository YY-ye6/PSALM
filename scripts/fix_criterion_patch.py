"""
补丁文件：修复 pretrain_criterion.py 中的数值不稳定问题

使用方法：
将此文件中的函数复制到 psalm/model/mask_decoder/mask_criterion/pretrain_criterion.py 中
替换对应的函数

修复内容：
1. loss_SEG_labels: 添加 pos_weight 的上限，防止极端值
2. dice_loss: 添加 epsilon 防止除零
3. sigmoid_ce_loss: 添加 clamp 防止极端值
"""

import torch
import torch.nn.functional as F

def dice_loss_fixed(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
        eps: float = 1e-5
):
    """
    修复版本的 DICE loss，添加了数值稳定性处理

    修复要点：
    1. 添加 epsilon 防止除零
    2. 使用 clamp 限制 num_masks 最小值
    3. 添加输入检查，检测 NaN
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)

    # 检查输入是否包含 NaN
    if torch.isnan(inputs).any() or torch.isnan(targets).any():
        print("Warning: NaN detected in dice_loss inputs")
        return torch.tensor(0.0, device=inputs.device, requires_grad=True)

    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)

    # 添加 epsilon 防止除零
    loss = 1 - (numerator + 1) / (denominator + 1 + eps)

    # 限制 num_masks 最小值，防止除以很小的数
    num_masks_clamped = max(num_masks, 1.0)

    return loss.sum() / num_masks_clamped


def sigmoid_ce_loss_fixed(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
):
    """
    修复版本的 sigmoid CE loss，添加了数值稳定性处理

    修复要点：
    1. 添加输入检查
    2. 限制 num_masks 最小值
    3. 使用 clamp 限制极端值
    """
    # 检查输入是否包含 NaN
    if torch.isnan(inputs).any() or torch.isnan(targets).any():
        print("Warning: NaN detected in sigmoid_ce_loss inputs")
        return torch.tensor(0.0, device=inputs.device, requires_grad=True)

    # Clamp inputs to prevent extreme values
    inputs = torch.clamp(inputs, min=-50, max=50)

    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

    # 限制 num_masks 最小值
    num_masks_clamped = max(num_masks, 1.0)

    return loss.mean(1).sum() / num_masks_clamped


# ========== PSALM_criterion 类中需要修改的方法 ==========

def loss_SEG_labels_fixed(self, outputs, targets, indices, num_masks):
    """
    修复版本的 loss_SEG_labels，添加了 pos_weight 上限

    修复要点：
    1. 限制 pos_weight 最大值为 99.0，防止极端值
    2. 限制 num_masks 最小值为 1.0
    3. 添加 NaN 检测
    """
    assert "pred_SEG_logits" in outputs
    pred_SEG_logits = outputs['pred_SEG_logits']
    if pred_SEG_logits is None:
        return {"loss_SEG_class": None}

    src_logits = pred_SEG_logits.float()
    target_query = torch.zeros_like(src_logits).to(src_logits.device)

    for i, (index_i, _) in enumerate(indices):
        target_query[i, index_i] = 1

    num_sample = src_logits.shape[0] * src_logits.shape[1]

    # 限制 num_masks 最小值，防止除零
    num_masks_clamped = max(num_masks, 1.0)

    # 计算 pos_weight，并限制最大值为 99.0
    pos_weight = (num_sample - num_masks_clamped) / num_masks_clamped
    pos_weight = min(pos_weight, 99.0)  # 添加上限

    loss_func = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight).to(src_logits.device)
    )
    loss_SEG_class = loss_func(src_logits, target_query)

    # 检测 NaN
    if torch.isnan(loss_SEG_class):
        print(f"Warning: NaN in loss_SEG_class. num_masks={num_masks}, pos_weight={pos_weight}")
        loss_SEG_class = torch.tensor(0.0, device=src_logits.device, requires_grad=True)

    losses = {"loss_SEG_class": loss_SEG_class}
    return losses


def loss_masks_fixed(self, outputs, targets, indices, num_masks):
    """
    修复版本的 loss_masks

    修复要点：
    1. 使用修复后的 dice_loss 和 sigmoid_ce_loss
    2. 限制 num_masks 最小值
    """
    assert "pred_masks" in outputs

    src_idx = self._get_src_permutation_idx(indices)
    tgt_idx = self._get_tgt_permutation_idx(indices)
    src_masks = outputs["pred_masks"]
    src_masks = src_masks[src_idx]

    from psalm.model.mask_decoder.Mask2Former_Simplify.utils.misc import nested_tensor_from_tensor_list
    from psalm.model.mask_decoder.Mask2Former_Simplify.utils.point_features import (
        point_sample,
        get_uncertain_point_coords_with_randomness
    )

    masks = [t["masks"] for t in targets]
    target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
    target_masks = target_masks.to(src_masks)
    target_masks = target_masks[tgt_idx]

    src_masks = src_masks[:, None]
    target_masks = target_masks[:, None]

    with torch.no_grad():
        def calculate_uncertainty(logits):
            assert logits.shape[1] == 1
            gt_class_logits = logits.clone()
            return -(torch.abs(gt_class_logits))

        point_coords = get_uncertain_point_coords_with_randomness(
            src_masks.float(),
            lambda logits: calculate_uncertainty(logits),
            self.num_points,
            self.oversample_ratio,
            self.importance_sample_ratio,
        )
        point_labels = point_sample(
            target_masks.float(),
            point_coords,
            align_corners=False,
        ).squeeze(1)

    point_logits = point_sample(
        src_masks.float(),
        point_coords,
        align_corners=False,
    ).squeeze(1)

    # 限制 num_masks 最小值
    num_masks_clamped = max(num_masks, 1.0)

    # 使用修复后的 loss 函数
    loss_mask = sigmoid_ce_loss_fixed(point_logits, point_labels, num_masks_clamped)
    loss_dice = dice_loss_fixed(point_logits, point_labels, num_masks_clamped)

    losses = {
        "loss_mask": loss_mask,
        "loss_dice": loss_dice,
    }

    del src_masks
    del target_masks
    return losses


# ========== 使用说明 ==========
print("""
修复说明：
1. 将上述函数复制到 pretrain_criterion.py 中
2. 替换原有的对应函数：
   - dice_loss -> dice_loss_fixed
   - sigmoid_ce_loss -> sigmoid_ce_loss_fixed
   - PSALM_criterion.loss_SEG_labels -> loss_SEG_labels_fixed
   - PSALM_criterion.loss_masks -> loss_masks_fixed

3. 更新 JIT 编译：
   dice_loss_jit = torch.jit.script(dice_loss_fixed)
   sigmoid_ce_loss_jit = torch.jit.script(sigmoid_ce_loss_fixed)

4. 在 PSALM_criterion 类中更新方法引用
""")
