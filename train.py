"""
Script de Treinamento para U-Net - Segmentação HE/EX
====================================================
"""

import os
import time
import json
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

import numpy as np
from tqdm import tqdm

from dataset import FGADRSegmentationDataset, get_training_augmentation, get_validation_augmentation
from model import create_unet, DiceBCELoss, dice_coefficient, iou_score


class Trainer:
    """
    Classe para gerenciar o treinamento do modelo U-Net
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        device: torch.device,
        checkpoint_dir: str = 'checkpoints',
        log_dir: str = 'runs',
        experiment_name: str = None
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        
        # Setup directories
        if experiment_name is None:
            experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        self.checkpoint_dir = Path(checkpoint_dir) / experiment_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_dir = Path(log_dir) / experiment_name
        self.writer = SummaryWriter(log_dir=str(self.log_dir))
        
        # Tracking
        self.current_epoch = 0
        self.best_val_dice = 0.0
        self.patience_counter = 0
        
        print(f"📂 Checkpoints: {self.checkpoint_dir}")
        print(f"📊 Logs: {self.log_dir}")
    
    def train_epoch(self) -> dict:
        """Treina por uma época"""
        self.model.train()
        
        running_loss = 0.0
        running_dice_he = 0.0
        running_dice_ex = 0.0
        running_iou_he = 0.0
        running_iou_ex = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch+1} [TRAIN]")
        
        for batch_idx, (images, masks) in enumerate(pbar):
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Loss
            loss = self.criterion(outputs, masks)
            
            # Backward
            loss.backward()
            self.optimizer.step()
            
            # Métricas
            with torch.no_grad():
                dice = dice_coefficient(outputs, masks)
                iou = iou_score(outputs, masks)
            
            # Acumular
            running_loss += loss.item()
            running_dice_he += dice[0].item()
            running_dice_ex += dice[1].item()
            running_iou_he += iou[0].item()
            running_iou_ex += iou[1].item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'dice_he': f"{dice[0].item():.3f}",
                'dice_ex': f"{dice[1].item():.3f}"
            })
        
        # Médias
        num_batches = len(self.train_loader)
        metrics = {
            'loss': running_loss / num_batches,
            'dice_he': running_dice_he / num_batches,
            'dice_ex': running_dice_ex / num_batches,
            'dice_mean': (running_dice_he + running_dice_ex) / (2 * num_batches),
            'iou_he': running_iou_he / num_batches,
            'iou_ex': running_iou_ex / num_batches,
        }
        
        return metrics
    
    def validate_epoch(self) -> dict:
        """Valida o modelo"""
        self.model.eval()
        
        running_loss = 0.0
        running_dice_he = 0.0
        running_dice_ex = 0.0
        running_iou_he = 0.0
        running_iou_ex = 0.0
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch+1} [VAL]")
        
        with torch.no_grad():
            for images, masks in pbar:
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # Forward
                outputs = self.model(images)
                
                # Loss
                loss = self.criterion(outputs, masks)
                
                # Métricas
                dice = dice_coefficient(outputs, masks)
                iou = iou_score(outputs, masks)
                
                # Acumular
                running_loss += loss.item()
                running_dice_he += dice[0].item()
                running_dice_ex += dice[1].item()
                running_iou_he += iou[0].item()
                running_iou_ex += iou[1].item()
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'dice_he': f"{dice[0].item():.3f}",
                    'dice_ex': f"{dice[1].item():.3f}"
                })
        
        # Médias
        num_batches = len(self.val_loader)
        metrics = {
            'loss': running_loss / num_batches,
            'dice_he': running_dice_he / num_batches,
            'dice_ex': running_dice_ex / num_batches,
            'dice_mean': (running_dice_he + running_dice_ex) / (2 * num_batches),
            'iou_he': running_iou_he / num_batches,
            'iou_ex': running_iou_ex / num_batches,
        }
        
        return metrics
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Salva checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_dice': self.best_val_dice,
        }
        
        filepath = self.checkpoint_dir / filename
        torch.save(checkpoint, filepath)
        
        if is_best:
            best_path = self.checkpoint_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
    
    def load_checkpoint(self, filepath: str):
        """Carrega checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_dice = checkpoint['best_val_dice']
    
    def train(self, num_epochs: int, patience: int = 10):
        """
        Loop de treinamento completo
        
        Args:
            num_epochs: Número total de épocas
            patience: Early stopping patience
        """
        print("\n" + "=" * 80)
        print(f"🚀 INICIANDO TREINAMENTO - {num_epochs} ÉPOCAS")
        print("=" * 80 + "\n")
        
        start_time = time.time()
        
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate_epoch()
            
            # Log to TensorBoard
            for key, value in train_metrics.items():
                self.writer.add_scalar(f'train/{key}', value, epoch)
            
            for key, value in val_metrics.items():
                self.writer.add_scalar(f'val/{key}', value, epoch)
            
            self.writer.add_scalar('learning_rate', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Print summary
            print(f"\n📈 Epoch {epoch+1}/{num_epochs} Summary:")
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, Dice: {train_metrics['dice_mean']:.4f} (HE: {train_metrics['dice_he']:.4f}, EX: {train_metrics['dice_ex']:.4f})")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, Dice: {val_metrics['dice_mean']:.4f} (HE: {val_metrics['dice_he']:.4f}, EX: {val_metrics['dice_ex']:.4f})")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Scheduler step
            self.scheduler.step(val_metrics['dice_mean'])
            
            # Check for best model (salva apenas o melhor)
            if val_metrics['dice_mean'] > self.best_val_dice:
                self.best_val_dice = val_metrics['dice_mean']
                self.patience_counter = 0
                self.save_checkpoint('best_model.pth', is_best=True)
                print(f"  ✨ Novo melhor modelo! Dice: {self.best_val_dice:.4f}")
            else:
                self.patience_counter += 1
                print(f"  ⏳ Patience: {self.patience_counter}/{patience}")
            
            # Early stopping
            if self.patience_counter >= patience:
                print(f"\n⛔ Early stopping após {patience} épocas sem melhora")
                break
            
            print("-" * 80)
        
        # Finalizar
        elapsed_time = time.time() - start_time
        hours = int(elapsed_time // 3600)
        minutes = int((elapsed_time % 3600) // 60)
        
        print("\n" + "=" * 80)
        print(f"✅ TREINAMENTO CONCLUÍDO!")
        print(f"⏱️  Tempo total: {hours}h {minutes}min")
        print(f"🏆 Melhor Dice: {self.best_val_dice:.4f}")
        print("=" * 80 + "\n")
        
        self.writer.close()


def setup_training(config):
    """
    Prepara todos os componentes para treinamento
    
    Args:
        config: Dicionário com configuração
    
    Returns:
        Trainer configurado e pronto para usar
    """
    from pathlib import Path
    import json
    from datetime import datetime
    
    # Adiciona nome do experimento se não existir
    if 'experiment_name' not in config:
        config['experiment_name'] = f"unet_{config['encoder_name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Salvar config
    config_dir = Path('configs')
    config_dir.mkdir(exist_ok=True)
    with open(config_dir / f"{config['experiment_name']}.json", 'w') as f:
        json.dump(config, f, indent=2)
    
    # Device
    device = torch.device(config['device'])
    
    # Dataset
    with open(config['train_split']) as f:
        train_patches = [line.strip() for line in f]
    
    with open(config['val_split']) as f:
        val_patches = [line.strip() for line in f]
    
    train_dataset = FGADRSegmentationDataset(
        train_patches,
        config['img_dir'],
        config['lbl_dir'],
        target_classes=[1, 2],
        target_size=config['target_size'],
        transform=get_training_augmentation(config['target_size']),
        is_training=True
    )
    
    val_dataset = FGADRSegmentationDataset(
        val_patches,
        config['img_dir'],
        config['lbl_dir'],
        target_classes=[1, 2],
        target_size=config['target_size'],
        transform=get_validation_augmentation(config['target_size']),
        is_training=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    # Modelo
    model = create_unet(
        encoder_name=config['encoder_name'],
        encoder_weights=config['encoder_weights'],
        in_channels=3,
        classes=config['num_classes'],
        activation=None
    )
    model = model.to(device)
    
    # Loss
    criterion = DiceBCELoss(dice_weight=config['dice_weight'])
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,
        min_lr=1e-7
    )
    
    # Criar Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        experiment_name=config['experiment_name']
    )
    
    return trainer


def get_config():
    """
    Retorna configuração padrão para treinamento
    
    Returns:
        Dict com configuração padrão
    """
    return {
        # Dados
        'data_dir': 'train',
        'img_dir': 'train/images',
        'lbl_dir': 'train/labels',
        'train_split': 'splits/train.txt',
        'val_split': 'splits/val.txt',
        'target_size': (512, 512),
        
        # Modelo
        'encoder_name': 'resnet34',
        'encoder_weights': 'imagenet',
        'num_classes': 2,
        
        # Treinamento
        'batch_size': 8,
        'num_epochs': 10,
        'learning_rate': 1e-4,
        'weight_decay': 1e-5,
        'patience': 15,
        
        # Loss
        'loss_name': 'dicebce',
        'dice_weight': 0.5,  # DiceBCE = 0.5*Dice + 0.5*BCE
        
        # Hardware
        'num_workers': 4,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }


def main():
    """Função principal para configurar e executar treinamento"""
    
    # ==================== CONFIGURAÇÃO ====================
    CONFIG = get_config()
    
    # Adiciona nome do experimento
    CONFIG['experiment_name'] = f"unet_{CONFIG['encoder_name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    print("\n" + "=" * 80)
    print("CONFIGURAÇÃO DO EXPERIMENTO")
    print("=" * 80)
    for key, value in CONFIG.items():
        print(f"  {key}: {value}")
    print("=" * 80 + "\n")
    
    # Salvar config
    config_dir = Path('configs')
    config_dir.mkdir(exist_ok=True)
    with open(config_dir / f"{CONFIG['experiment_name']}.json", 'w') as f:
        json.dump(CONFIG, f, indent=2)
    
    # ==================== DEVICE ====================
    device = torch.device(CONFIG['device'])
    print(f"🖥️  Device: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memória disponível: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB\n")
    
    # ==================== DATASET ====================
    print("📦 Carregando datasets...")
    
    # Carregar splits
    with open(CONFIG['train_split']) as f:
        train_patches = [line.strip() for line in f]
    
    with open(CONFIG['val_split']) as f:
        val_patches = [line.strip() for line in f]
    
    print(f"✓ Train: {len(train_patches)} patches")
    print(f"✓ Val: {len(val_patches)} patches\n")
    
    # Criar datasets
    train_dataset = FGADRSegmentationDataset(
        train_patches,
        CONFIG['img_dir'],
        CONFIG['lbl_dir'],
        target_classes=[1, 2],
        target_size=CONFIG['target_size'],
        transform=get_training_augmentation(CONFIG['target_size']),
        is_training=True
    )
    
    val_dataset = FGADRSegmentationDataset(
        val_patches,
        CONFIG['img_dir'],
        CONFIG['lbl_dir'],
        target_classes=[1, 2],
        target_size=CONFIG['target_size'],
        transform=get_validation_augmentation(CONFIG['target_size']),
        is_training=False
    )
    
    # Criar dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        pin_memory=True
    )
    
    print(f"✓ Train batches: {len(train_loader)}")
    print(f"✓ Val batches: {len(val_loader)}\n")
    
    # ==================== MODELO ====================
    print("🏗️  Criando modelo...")
    model = create_unet(
        encoder_name=CONFIG['encoder_name'],
        encoder_weights=CONFIG['encoder_weights'],
        in_channels=3,
        classes=CONFIG['num_classes'],
        activation=None
    )
    
    model = model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"✓ Modelo: U-Net com {CONFIG['encoder_name']}")
    print(f"  Total params: {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}\n")
    
    # ==================== LOSS & OPTIMIZER ====================
    criterion = DiceBCELoss(dice_weight=CONFIG['dice_weight'])
    
    optimizer = AdamW(
        model.parameters(),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )
    
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,
        min_lr=1e-7
    )
    
    print("⚙️  Configuração de otimização:")
    print(f"  Loss: DiceBCE (dice_weight={CONFIG['dice_weight']})")
    print(f"  Optimizer: AdamW (lr={CONFIG['learning_rate']}, wd={CONFIG['weight_decay']})")
    print(f"  Scheduler: ReduceLROnPlateau (factor=0.5, patience=5)\n")
    
    # ==================== TRAINER ====================
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        experiment_name=CONFIG['experiment_name']
    )
    
    # ==================== TREINAR ====================
    trainer.train(
        num_epochs=CONFIG['num_epochs'],
        patience=CONFIG['patience']
    )


if __name__ == "__main__":
    main()
