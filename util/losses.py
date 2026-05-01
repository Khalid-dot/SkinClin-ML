import torch
from torch.nn import functional as F

class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, outputs, targets):
        if not isinstance(outputs, torch.Tensor):
            outputs, _ = outputs

        outputs = outputs.float()
        
        # 1. Align Batch Sizes (Handles Repeated Augmentation)
        if targets.shape[0] != outputs.shape[0]:
            targets = targets[:outputs.shape[0]]

        # 2. Check if we are using Mixup (Soft Labels) or Hard Labels
        if targets.ndim == 1:
            # --- HARD LABELS CASE ---
            logpt = F.log_softmax(outputs, dim=1)
            target_idx = targets.view(-1, 1).long()
            logpt = logpt.gather(1, target_idx).view(-1)
            pt = logpt.exp()
            ce_loss = -logpt
        else:
            # --- SOFT LABELS (MIXUP) CASE ---
            # targets shape is [batch_size, num_classes]
            log_probs = F.log_softmax(outputs, dim=1)
            # Cross Entropy with soft targets: -sum(p * log(q))
            ce_loss = -(targets * log_probs).sum(dim=1)
            pt = torch.exp(-ce_loss)

        # 3. Apply Focal Component
        # Safety clamp to avoid NaNs
        pt = torch.clamp(pt, min=1e-6, max=1.0)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
# class FocalLoss(torch.nn.Module):
#     def __init__(self, alpha=1, gamma=2, reduction='mean'):
#         super(FocalLoss, self).__init__()
#         self.alpha = alpha
#         self.gamma = gamma
#         self.reduction = reduction
    # def forward(self, image_inputs, outputs, targets):
    #     if not isinstance(outputs, torch.Tensor):
    #         outputs, _ = outputs

    #     outputs = outputs.float()

    #     if targets.ndim == 1 or (targets.ndim == 2 and targets.shape[1] == 1):
    #         # hard labels
    #         targets = targets.view(-1).long()
    #         ce_loss = F.cross_entropy(outputs, targets, reduction='none')
    #     else:
    #         # soft labels from Mixup
    #         targets = targets.float()
    #         if targets.shape[0] != outputs.shape[0]:
    #             targets = targets[:outputs.shape[0]]
    #         log_probs = F.log_softmax(outputs, dim=1)
    #         ce_loss = -(targets * log_probs).sum(dim=1)

    #     pt = torch.exp(-ce_loss)
    #     pt = torch.clamp(pt, min=1e-6, max=1.0)
    #     focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss

    #     if self.reduction == 'mean':
    #         return focal_loss.mean()
    #     elif self.reduction == 'sum':
    #         return focal_loss.sum()
    #     else:
    #         return focal_loss
            
class DistillationLoss(torch.nn.Module):
    """
    This module wraps a standard criterion and adds an extra knowledge distillation loss by
    taking a teacher model prediction and using it as additional supervision.
    """

    def __init__(self, base_criterion: torch.nn.Module, teacher_model: torch.nn.Module,
                 distillation_type: str, alpha: float, tau: float):
        super().__init__()
        self.base_criterion = base_criterion
        self.teacher_model = teacher_model
        assert distillation_type in ['none', 'soft', 'hard']
        self.distillation_type = distillation_type
        self.alpha = alpha
        self.tau = tau

    def forward(self, inputs, outputs, labels):
        """
        Args:
            inputs: The original inputs that are feed to the teacher model
            outputs: the outputs of the model to be trained. It is expected to be
                either a Tensor, or a Tuple[Tensor, Tensor], with the original output
                in the first position and the distillation predictions as the second output
            labels: the labels for the base criterion
        """
        outputs_kd = None
        if not isinstance(outputs, torch.Tensor):
            # assume that the model outputs a tuple of [outputs, outputs_kd]
            outputs, outputs_kd = outputs
        base_loss = self.base_criterion(outputs, labels)
        if self.distillation_type == 'none':
            return base_loss

        if outputs_kd is None:
            raise ValueError("When knowledge distillation is enabled, the model is "
                             "expected to return a Tuple[Tensor, Tensor] with the output of the "
                             "class_token and the dist_token")
        # don't backprop throught the teacher
        with torch.no_grad():
            teacher_outputs = self.teacher_model(inputs)

        if self.distillation_type == 'soft':
            T = self.tau
            # taken from https://github.com/peterliht/knowledge-distillation-pytorch/blob/master/model/net.py#L100
            # with slight modifications
            distillation_loss = F.kl_div(
                F.log_softmax(outputs_kd / T, dim=1),
                F.log_softmax(teacher_outputs / T, dim=1),
                reduction='sum',
                log_target=True
            ) * (T * T) / outputs_kd.numel()
        elif self.distillation_type == 'hard':
            distillation_loss = F.cross_entropy(
                outputs_kd, teacher_outputs.argmax(dim=1))

        loss = base_loss * (1 - self.alpha) + distillation_loss * self.alpha
        return loss
