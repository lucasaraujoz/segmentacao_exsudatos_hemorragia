"""
Modelo U-Net e Loss Functions para Segmentação de HE/EX
========================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
from typing import Optional


def create_unet(
    encoder_name: str = "resnet34",
    encoder_weights: str = "imagenet",
    in_channels: int = 3,
    classes: int = 2,
    activation: Optional[str] = None
) -> nn.Module:
    """
    Cria modelo U-Net usando segmentation_models_pytorch
    
    Args:
        encoder_name: Encoder backbone ('resnet34', 'efficientnet-b0', etc.)
        encoder_weights: Pesos pré-treinados ('imagenet' ou None)
        in_channels: Canais de entrada (3 para RGB)
        classes: Número de canais de saída (2 para HE, EX)
        activation: Ativação final (None = sem ativação, usar com BCEWithLogitsLoss)
    
    Returns:
        Modelo U-Net
    """
    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
        activation=activation
    )
    
    return model


class DiceLoss(nn.Module):
    """
    Dice Loss para segmentação
    
    Dice = 2 * |X ∩ Y| / (|X| + |Y|)
    Loss = 1 - Dice
    
    Args:
        smooth: Suavização para evitar divisão por zero
        eps: Epsilon para estabilidade numérica
    """
    
    def __init__(self, smooth: float = 1.0, eps: float = 1e-7):
        super().__init__()
        self.smooth = smooth
        self.eps = eps
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits (sem sigmoid/softmax)
            target: (B, C, H, W) máscaras binárias {0, 1}
        
        Returns:
            loss: Escalar
        """
        # Aplicar sigmoid para obter probabilidades
        pred = torch.sigmoid(pred)
        
        # Flatten
        pred = pred.view(pred.size(0), pred.size(1), -1)  # (B, C, H*W)
        target = target.view(target.size(0), target.size(1), -1)
        
        # Calcular interseção e somas
        intersection = (pred * target).sum(dim=2)  # (B, C)
        pred_sum = pred.sum(dim=2)
        target_sum = target.sum(dim=2)
        
        # Dice coefficient
        dice = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth + self.eps)
        
        # Média sobre canais e batch
        dice_loss = 1.0 - dice.mean()
        
        return dice_loss


class DiceBCELoss(nn.Module):
    """
    Combinação de Dice Loss + BCE Loss
    
    Loss = α * Dice + (1-α) * BCE
    
    Args:
        dice_weight: Peso da Dice Loss (default: 0.5)
        smooth: Suavização para Dice
    """
    
    def __init__(self, dice_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = 1.0 - dice_weight
        self.dice_loss = DiceLoss(smooth=smooth)
        self.bce_loss = nn.BCEWithLogitsLoss()
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, C, H, W) máscaras binárias
        
        Returns:
            loss: Escalar
        """
        dice = self.dice_loss(pred, target)
        bce = self.bce_loss(pred, target)
        
        total_loss = self.dice_weight * dice + self.bce_weight * bce
        
        return total_loss


class FocalLoss(nn.Module):
    """
    Focal Loss para lidar com desbalanceamento
    
    FL(p_t) = -α * (1 - p_t)^γ * log(p_t)
    
    Args:
        alpha: Peso para balancear classes
        gamma: Fator de foco (default: 2.0)
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, C, H, W) máscaras binárias
        
        Returns:
            loss: Escalar
        """
        # BCE loss
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        
        # Calcular p_t
        pred_prob = torch.sigmoid(pred)
        p_t = target * pred_prob + (1 - target) * (1 - pred_prob)
        
        # Focal weight
        focal_weight = (1 - p_t) ** self.gamma
        
        # Focal loss
        focal_loss = self.alpha * focal_weight * bce_loss
        
        return focal_loss.mean()


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, smooth: float = 1.0) -> torch.Tensor:
    """
    Calcula Dice Coefficient (métrica, não loss)
    
    Args:
        pred: (B, C, H, W) logits ou probabilidades
        target: (B, C, H, W) máscaras binárias
        threshold: Limiar para binarização (default: 0.5)
        smooth: Suavização
    
    Returns:
        dice: (C,) Dice por canal
    """
    # Aplicar sigmoid se necessário
    if pred.min() < 0 or pred.max() > 1:
        pred = torch.sigmoid(pred)
    
    # Binarizar
    pred = (pred > threshold).float()
    
    # Flatten
    pred = pred.view(pred.size(0), pred.size(1), -1)
    target = target.view(target.size(0), target.size(1), -1)
    
    # Calcular Dice por canal
    intersection = (pred * target).sum(dim=(0, 2))  # (C,)
    pred_sum = pred.sum(dim=(0, 2))
    target_sum = target.sum(dim=(0, 2))
    
    dice = (2.0 * intersection + smooth) / (pred_sum + target_sum + smooth)
    
    return dice


def iou_score(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, smooth: float = 1e-7) -> torch.Tensor:
    """
    Calcula IoU (Intersection over Union)
    
    Args:
        pred: (B, C, H, W) logits ou probabilidades
        target: (B, C, H, W) máscaras binárias
        threshold: Limiar para binarização
        smooth: Epsilon para estabilidade
    
    Returns:
        iou: (C,) IoU por canal
    """
    # Aplicar sigmoid se necessário
    if pred.min() < 0 or pred.max() > 1:
        pred = torch.sigmoid(pred)
    
    # Binarizar
    pred = (pred > threshold).float()
    
    # Flatten
    pred = pred.view(pred.size(0), pred.size(1), -1)
    target = target.view(target.size(0), target.size(1), -1)
    
    # Calcular IoU por canal
    intersection = (pred * target).sum(dim=(0, 2))  # (C,)
    union = pred.sum(dim=(0, 2)) + target.sum(dim=(0, 2)) - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return iou


# Teste do modelo
if __name__ == "__main__":
    print("=" * 80)
    print("TESTANDO MODELO E LOSS FUNCTIONS")
    print("=" * 80)
    
    # Criar modelo
    print("\n📦 Criando modelo U-Net...")
    model = create_unet(
        encoder_name='resnet34',
        encoder_weights='imagenet',
        in_channels=3,
        classes=2,
        activation=None
    )
    
    # Contar parâmetros
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"✓ Modelo criado")
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    
    # Testar forward pass
    print("\n🔄 Testando forward pass...")
    batch_size = 4
    x = torch.randn(batch_size, 3, 512, 512)
    
    model.eval()
    with torch.no_grad():
        y = model(x)
    
    print(f"✓ Input shape: {x.shape}")
    print(f"✓ Output shape: {y.shape}")
    print(f"  Output range: [{y.min():.3f}, {y.max():.3f}]")
    
    # Testar loss functions
    print("\n📐 Testando loss functions...")
    
    # Criar target fictício
    target = torch.randint(0, 2, (batch_size, 2, 512, 512)).float()
    
    # Dice Loss
    dice_loss_fn = DiceLoss()
    dice_loss = dice_loss_fn(y, target)
    print(f"✓ Dice Loss: {dice_loss.item():.4f}")
    
    # DiceBCE Loss
    dice_bce_loss_fn = DiceBCELoss(dice_weight=0.5)
    dice_bce_loss = dice_bce_loss_fn(y, target)
    print(f"✓ DiceBCE Loss: {dice_bce_loss.item():.4f}")
    
    # Focal Loss
    focal_loss_fn = FocalLoss(alpha=0.25, gamma=2.0)
    focal_loss = focal_loss_fn(y, target)
    print(f"✓ Focal Loss: {focal_loss.item():.4f}")
    
    # Testar métricas
    print("\n📊 Testando métricas...")
    
    dice = dice_coefficient(y, target, threshold=0.5)
    print(f"✓ Dice Coefficient: HE={dice[0]:.4f}, EX={dice[1]:.4f}")
    
    iou = iou_score(y, target, threshold=0.5)
    print(f"✓ IoU Score: HE={iou[0]:.4f}, EX={iou[1]:.4f}")
    
    print("\n" + "=" * 80)
    print("✅ MODELO E LOSSES FUNCIONANDO!")
    print("=" * 80)
