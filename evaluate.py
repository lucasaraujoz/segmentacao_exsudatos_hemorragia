"""
Script de Avaliação - Teste do Modelo Treinado
==============================================
"""

import os
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import numpy as np
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import FGADRSegmentationDataset, get_validation_augmentation
from model import create_unet, dice_coefficient, iou_score


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    save_dir: str = 'evaluation_results'
):
    """
    Avalia modelo no conjunto de teste
    
    Args:
        model: Modelo treinado
        test_loader: DataLoader de teste
        device: Device (cuda/cpu)
        save_dir: Diretório para salvar resultados
    
    Returns:
        results: Dict com métricas agregadas
    """
    model.eval()
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
    
    # Acumuladores
    all_dice_he = []
    all_dice_ex = []
    all_iou_he = []
    all_iou_ex = []
    
    # Acumuladores por patch
    patch_results = []
    
    print("\n" + "=" * 80)
    print("📊 AVALIANDO MODELO NO CONJUNTO DE TESTE")
    print("=" * 80 + "\n")
    
    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(tqdm(test_loader, desc="Avaliando")):
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward
            outputs = model(images)
            
            # Métricas
            dice = dice_coefficient(outputs, masks)
            iou = iou_score(outputs, masks)
            
            # Acumular
            all_dice_he.append(dice[0].item())
            all_dice_ex.append(dice[1].item())
            all_iou_he.append(iou[0].item())
            all_iou_ex.append(iou[1].item())
            
            # Salvar por patch
            for i in range(images.size(0)):
                patch_results.append({
                    'batch': batch_idx,
                    'idx': i,
                    'dice_he': dice[0].item(),
                    'dice_ex': dice[1].item(),
                    'iou_he': iou[0].item(),
                    'iou_ex': iou[1].item(),
                })
    
    # Calcular estatísticas agregadas
    results = {
        'dice_he': {
            'mean': np.mean(all_dice_he),
            'std': np.std(all_dice_he),
            'median': np.median(all_dice_he),
            'min': np.min(all_dice_he),
            'max': np.max(all_dice_he),
        },
        'dice_ex': {
            'mean': np.mean(all_dice_ex),
            'std': np.std(all_dice_ex),
            'median': np.median(all_dice_ex),
            'min': np.min(all_dice_ex),
            'max': np.max(all_dice_ex),
        },
        'iou_he': {
            'mean': np.mean(all_iou_he),
            'std': np.std(all_iou_he),
            'median': np.median(all_iou_he),
            'min': np.min(all_iou_he),
            'max': np.max(all_iou_he),
        },
        'iou_ex': {
            'mean': np.mean(all_iou_ex),
            'std': np.std(all_iou_ex),
            'median': np.median(all_iou_ex),
            'min': np.min(all_iou_ex),
            'max': np.max(all_iou_ex),
        },
        'dice_mean': {
            'mean': (np.mean(all_dice_he) + np.mean(all_dice_ex)) / 2,
            'std': (np.std(all_dice_he) + np.std(all_dice_ex)) / 2,
        },
        'num_samples': len(all_dice_he),
    }
    
    # Salvar resultados
    with open(save_dir / 'test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    with open(save_dir / 'patch_results.json', 'w') as f:
        json.dump(patch_results, f, indent=2)
    
    # Print
    print("\n📈 RESULTADOS NO TESTE:")
    print("=" * 80)
    print(f"\nDice Coefficient (HE - Hemorragias):")
    print(f"  Mean:   {results['dice_he']['mean']:.4f} ± {results['dice_he']['std']:.4f}")
    print(f"  Median: {results['dice_he']['median']:.4f}")
    print(f"  Range:  [{results['dice_he']['min']:.4f}, {results['dice_he']['max']:.4f}]")
    
    print(f"\nDice Coefficient (EX - Exudatos):")
    print(f"  Mean:   {results['dice_ex']['mean']:.4f} ± {results['dice_ex']['std']:.4f}")
    print(f"  Median: {results['dice_ex']['median']:.4f}")
    print(f"  Range:  [{results['dice_ex']['min']:.4f}, {results['dice_ex']['max']:.4f}]")
    
    print(f"\nDice Coefficient (Média HE+EX):")
    print(f"  Mean:   {results['dice_mean']['mean']:.4f}")
    
    print(f"\nIoU Score (HE):")
    print(f"  Mean:   {results['iou_he']['mean']:.4f} ± {results['iou_he']['std']:.4f}")
    
    print(f"\nIoU Score (EX):")
    print(f"  Mean:   {results['iou_ex']['mean']:.4f} ± {results['iou_ex']['std']:.4f}")
    
    print(f"\n✓ Total amostras: {results['num_samples']}")
    print("=" * 80 + "\n")
    
    return results


def visualize_predictions(
    model: nn.Module,
    test_dataset: FGADRSegmentationDataset,
    device: torch.device,
    num_samples: int = 10,
    save_dir: str = 'evaluation_results/visualizations'
):
    """
    Visualiza predições do modelo
    
    Args:
        model: Modelo treinado
        test_dataset: Dataset de teste
        device: Device
        num_samples: Número de amostras a visualizar
        save_dir: Diretório para salvar
    """
    model.eval()
    
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n📸 Gerando visualizações...")
    
    # Selecionar amostras aleatórias
    indices = np.random.choice(len(test_dataset), min(num_samples, len(test_dataset)), replace=False)
    
    for idx in tqdm(indices, desc="Visualizando"):
        img, mask_true = test_dataset[idx]
        
        # Prediction
        with torch.no_grad():
            img_batch = img.unsqueeze(0).to(device)
            output = model(img_batch)
            mask_pred = torch.sigmoid(output).squeeze(0).cpu()
        
        # Desnormalizar imagem
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img_vis = img * std + mean
        img_vis = img_vis.permute(1, 2, 0).numpy()
        img_vis = np.clip(img_vis, 0, 1)
        
        # Binarizar predição
        mask_pred_bin = (mask_pred > 0.5).float()
        
        # Criar figura
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        
        # Row 1: Ground Truth
        axes[0, 0].imshow(img_vis)
        axes[0, 0].set_title("Imagem Original")
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(img_vis)
        axes[0, 1].imshow(mask_true[0].numpy(), alpha=0.5, cmap='Reds')
        axes[0, 1].set_title(f"GT HE ({mask_true[0].sum():.0f} px)")
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(img_vis)
        axes[0, 2].imshow(mask_true[1].numpy(), alpha=0.5, cmap='Blues')
        axes[0, 2].set_title(f"GT EX ({mask_true[1].sum():.0f} px)")
        axes[0, 2].axis('off')
        
        combined_gt = np.zeros((*mask_true.shape[1:], 3))
        combined_gt[:, :, 0] = mask_true[0].numpy()
        combined_gt[:, :, 2] = mask_true[1].numpy()
        axes[0, 3].imshow(img_vis)
        axes[0, 3].imshow(combined_gt, alpha=0.5)
        axes[0, 3].set_title("GT HE+EX")
        axes[0, 3].axis('off')
        
        # Row 2: Predictions
        axes[1, 0].imshow(img_vis)
        axes[1, 0].set_title("Imagem Original")
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(img_vis)
        axes[1, 1].imshow(mask_pred_bin[0].numpy(), alpha=0.5, cmap='Reds')
        axes[1, 1].set_title(f"Pred HE ({mask_pred_bin[0].sum():.0f} px)")
        axes[1, 1].axis('off')
        
        axes[1, 2].imshow(img_vis)
        axes[1, 2].imshow(mask_pred_bin[1].numpy(), alpha=0.5, cmap='Blues')
        axes[1, 2].set_title(f"Pred EX ({mask_pred_bin[1].sum():.0f} px)")
        axes[1, 2].axis('off')
        
        combined_pred = np.zeros((*mask_pred_bin.shape[1:], 3))
        combined_pred[:, :, 0] = mask_pred_bin[0].numpy()
        combined_pred[:, :, 2] = mask_pred_bin[1].numpy()
        axes[1, 3].imshow(img_vis)
        axes[1, 3].imshow(combined_pred, alpha=0.5)
        axes[1, 3].set_title("Pred HE+EX")
        axes[1, 3].axis('off')
        
        plt.suptitle(f"Sample {idx}", fontsize=14, y=0.98)
        
        plt.tight_layout()
        plt.savefig(save_dir / f'prediction_{idx:03d}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    print(f"✓ Salvas {len(indices)} visualizações em {save_dir}\n")


def evaluate_from_config(config: dict) -> dict:
    """
    Avalia modelo a partir de configuração
    
    Args:
        config: Dicionário com:
            - checkpoint_path: Path do checkpoint
            - data_dir: Diretório do dataset (padrão: 'train')
            - batch_size: Batch size (padrão: 8)
            - num_visualizations: Número de visualizações (padrão: 20)
            - output_dir: Diretório de saída (padrão: 'evaluation_results')
    
    Returns:
        Dict com métricas e informações do teste
    """
    # Config com defaults
    checkpoint_path = config.get('checkpoint_path')
    data_dir = config.get('data_dir', 'train')
    batch_size = config.get('batch_size', 8)
    num_viz = config.get('num_visualizations', 20)
    output_dir = config.get('output_dir', 'evaluation_results')
    
    img_dir = f"{data_dir}/images"
    lbl_dir = f"{data_dir}/labels"
    test_split = 'splits/test.txt'
    target_size = (512, 512)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Dataset
    with open(test_split) as f:
        test_patches = [line.strip() for line in f]
    
    test_dataset = FGADRSegmentationDataset(
        test_patches,
        img_dir,
        lbl_dir,
        target_classes=[1, 2],
        target_size=target_size,
        transform=get_validation_augmentation(target_size),
        is_training=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # Modelo
    model = create_unet(
        encoder_name='resnet34',
        encoder_weights=None,
        in_channels=3,
        classes=2,
        activation=None
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"✓ Modelo carregado: {checkpoint_path}")
    print(f"  Época: {checkpoint['epoch']}, Val Dice: {checkpoint['best_val_dice']:.4f}\n")
    
    # Avaliar
    results = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        save_dir=output_dir
    )
    
    # Visualizar
    visualize_predictions(
        model=model,
        test_dataset=test_dataset,
        device=device,
        num_samples=num_viz,
        save_dir=f"{output_dir}/visualizations"
    )
    
    # Adiciona info do checkpoint
    results['checkpoint_epoch'] = checkpoint['epoch']
    results['val_dice'] = checkpoint['best_val_dice']
    results['num_samples'] = len(test_patches)
    
    return results


def main():
    """Função principal para avaliação"""
    
    # ==================== CONFIGURAÇÃO ====================
    CONFIG = {
        'checkpoint_path': 'checkpoints/unet_resnet34_20251227_024307/best_model.pth',
        'img_dir': 'train/images',
        'lbl_dir': 'train/labels',
        'test_split': 'splits/test.txt',
        'target_size': (512, 512),
        'batch_size': 8,
        'num_workers': 4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'num_visualizations': 20,
    }
    
    print("\n" + "=" * 80)
    print("CONFIGURAÇÃO DA AVALIAÇÃO")
    print("=" * 80)
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")
    print("=" * 80 + "\n")
    
    # Device
    device = torch.device(CONFIG['device'])
    print(f"🖥️  Device: {device}\n")
    
    # ==================== DATASET ====================
    print("📦 Carregando dataset de teste...")
    
    with open(CONFIG['test_split']) as f:
        test_patches = [line.strip() for line in f]
    
    print(f"✓ Test: {len(test_patches)} patches\n")
    
    test_dataset = FGADRSegmentationDataset(
        test_patches,
        CONFIG['img_dir'],
        CONFIG['lbl_dir'],
        target_classes=[1, 2],
        target_size=CONFIG['target_size'],
        transform=get_validation_augmentation(CONFIG['target_size']),
        is_training=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        pin_memory=True
    )
    
    # ==================== MODELO ====================
    print("🏗️  Carregando modelo...")
    
    model = create_unet(
        encoder_name='resnet34',
        encoder_weights=None,  # Não carregar pesos ImageNet
        in_channels=3,
        classes=2,
        activation=None
    )
    
    # Carregar checkpoint
    checkpoint = torch.load(CONFIG['checkpoint_path'], map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    print(f"✓ Modelo carregado de: {CONFIG['checkpoint_path']}")
    print(f"  Época do checkpoint: {checkpoint['epoch']}")
    print(f"  Melhor Dice (val): {checkpoint['best_val_dice']:.4f}\n")
    
    # ==================== AVALIAR ====================
    results = evaluate_model(
        model=model,
        test_loader=test_loader,
        device=device,
        save_dir='evaluation_results'
    )
    
    # ==================== VISUALIZAR ====================
    visualize_predictions(
        model=model,
        test_dataset=test_dataset,
        device=device,
        num_samples=CONFIG['num_visualizations'],
        save_dir='evaluation_results/visualizations'
    )
    
    print("\n✅ AVALIAÇÃO CONCLUÍDA!\n")


if __name__ == "__main__":
    main()
