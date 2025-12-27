"""
PyTorch Dataset para FGADR - Segmentação de HE e EX
=====================================================
Dataset customizado para carregar imagens de retina e máscaras de segmentação
"""

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Tuple, Optional, Callable
import albumentations as A
from albumentations.pytorch import ToTensorV2


class FGADRSegmentationDataset(Dataset):
    """
    Dataset para segmentação de Hemorragias (HE) e Exudatos (EX) em imagens de retina
    
    Args:
        patch_list: Lista de nomes de patches (ex: ['100_2.jpg', '105_1.jpg', ...])
        img_dir: Diretório com imagens
        lbl_dir: Diretório com labels YOLO
        target_classes: Classes a segmentar (default: [1, 2] para HE, EX)
        target_size: Tamanho alvo (H, W) (default: 512x512)
        transform: Transformações albumentations (opcional)
        is_training: Se True, aplica augmentations
    """
    
    def __init__(
        self,
        patch_list: List[str],
        img_dir: str,
        lbl_dir: str,
        target_classes: List[int] = [1, 2],
        target_size: Tuple[int, int] = (512, 512),
        transform: Optional[Callable] = None,
        is_training: bool = True
    ):
        self.patches = patch_list
        self.img_dir = Path(img_dir)
        self.lbl_dir = Path(lbl_dir)
        self.target_classes = target_classes
        self.target_size = target_size
        self.transform = transform
        self.is_training = is_training
        
        # Validar que arquivos existem
        self._validate_files()
    
    def _validate_files(self):
        """Valida que imagens e labels existem"""
        missing_images = []
        missing_labels = []
        
        for patch in self.patches:
            img_path = self.img_dir / patch
            lbl_path = self.lbl_dir / patch.replace('.jpg', '.txt')
            
            if not img_path.exists():
                missing_images.append(patch)
            if not lbl_path.exists():
                missing_labels.append(patch)
        
        if missing_images:
            print(f"⚠️  {len(missing_images)} imagens faltando")
        if missing_labels:
            print(f"⚠️  {len(missing_labels)} labels faltando")
    
    def __len__(self) -> int:
        return len(self.patches)
    
    def _yolo_to_mask(self, label_path: Path, img_shape: Tuple[int, int]) -> np.ndarray:
        """
        Converte anotações YOLO para máscara pixel-wise
        
        Args:
            label_path: Caminho para arquivo .txt YOLO
            img_shape: (H, W) da imagem original
        
        Returns:
            mask: (H, W, num_classes) máscara binária
        """
        h, w = img_shape
        mask = np.zeros((h, w, len(self.target_classes)), dtype=np.uint8)
        
        if not label_path.exists():
            return mask
        
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            
            cls = int(parts[0])
            
            # Filtrar classes não desejadas
            if cls not in self.target_classes:
                continue
            
            # Parsear coordenadas
            coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
            coords = coords.reshape(-1, 2)
            
            # Desnormalizar coordenadas
            coords[:, 0] *= w  # x
            coords[:, 1] *= h  # y
            coords = coords.astype(np.int32)
            
            # Preencher polígono no canal correspondente
            channel_idx = self.target_classes.index(cls)
            temp_mask = mask[:, :, channel_idx].copy()
            cv2.fillPoly(temp_mask, [coords], 1)
            mask[:, :, channel_idx] = temp_mask
        
        return mask
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retorna uma amostra do dataset
        
        Returns:
            image: Tensor (3, H, W) normalizado [0, 1]
            mask: Tensor (num_classes, H, W) binário {0, 1}
        """
        patch_name = self.patches[idx]
        
        # Carregar imagem
        img_path = self.img_dir / patch_name
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        
        # Gerar máscara
        lbl_path = self.lbl_dir / patch_name.replace('.jpg', '.txt')
        mask = self._yolo_to_mask(lbl_path, (h, w))
        
        # Redimensionar para target_size
        if (h, w) != self.target_size:
            img = cv2.resize(img, (self.target_size[1], self.target_size[0]))
            mask = cv2.resize(mask, (self.target_size[1], self.target_size[0]), 
                            interpolation=cv2.INTER_NEAREST)
        
        # Aplicar transformações (albumentations)
        if self.transform:
            transformed = self.transform(image=img, mask=mask)
            img = transformed['image']
            mask = transformed['mask']
            # Albumentations ToTensorV2 converte img mas não faz permute da mask
            if isinstance(mask, np.ndarray):
                mask = torch.from_numpy(mask).permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
            elif len(mask.shape) == 3 and mask.shape[-1] in [2, 3]:
                mask = mask.permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
        else:
            # Normalizar manualmente se não há transform
            img = img.astype(np.float32) / 255.0
            img = torch.from_numpy(img).permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
            mask = torch.from_numpy(mask).permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
        
        return img, mask.float()


def get_training_augmentation(target_size: Tuple[int, int] = (512, 512)):
    """
    Augmentations para treino
    
    Inclui:
    - Flips horizontais/verticais
    - Rotações
    - Shift/Scale/Rotate
    - Ajustes de brilho/contraste
    - CLAHE (melhora contraste em retina)
    - Normalização
    """
    return A.Compose([
        # Geometric transforms
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.1, 
            scale_limit=0.1, 
            rotate_limit=15, 
            border_mode=cv2.BORDER_CONSTANT,
            value=0,
            p=0.5
        ),
        
        # Photometric transforms
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.3
        ),
        A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.3),
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=10,
            p=0.2
        ),
        
        # Normalization
        A.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet stats
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ])


def get_validation_augmentation(target_size: Tuple[int, int] = (512, 512)):
    """
    Apenas normalização para validação/teste
    """
    return A.Compose([
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
        ToTensorV2(),
    ])


def create_dataloaders(
    train_patches: List[str],
    val_patches: List[str],
    test_patches: List[str],
    img_dir: str = 'train/images',
    lbl_dir: str = 'train/labels',
    batch_size: int = 8,
    num_workers: int = 4,
    target_size: Tuple[int, int] = (512, 512)
):
    """
    Cria DataLoaders para train/val/test
    
    Args:
        train_patches, val_patches, test_patches: Listas de patches
        img_dir, lbl_dir: Diretórios de imagens e labels
        batch_size: Tamanho do batch
        num_workers: Workers para carregamento paralelo
        target_size: Tamanho das imagens/máscaras
    
    Returns:
        train_loader, val_loader, test_loader
    """
    from torch.utils.data import DataLoader
    
    # Criar datasets
    train_dataset = FGADRSegmentationDataset(
        train_patches,
        img_dir,
        lbl_dir,
        target_classes=[1, 2],
        target_size=target_size,
        transform=get_training_augmentation(target_size),
        is_training=True
    )
    
    val_dataset = FGADRSegmentationDataset(
        val_patches,
        img_dir,
        lbl_dir,
        target_classes=[1, 2],
        target_size=target_size,
        transform=get_validation_augmentation(target_size),
        is_training=False
    )
    
    test_dataset = FGADRSegmentationDataset(
        test_patches,
        img_dir,
        lbl_dir,
        target_classes=[1, 2],
        target_size=target_size,
        transform=get_validation_augmentation(target_size),
        is_training=False
    )
    
    # Criar dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


# Teste do dataset
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    print("=" * 80)
    print("TESTANDO DATASET")
    print("=" * 80)
    
    # Carregar splits
    with open('splits/train.txt') as f:
        train_patches = [line.strip() for line in f]
    
    print(f"\n✓ Carregados {len(train_patches)} patches de treino")
    
    # Criar dataset
    dataset = FGADRSegmentationDataset(
        train_patches[:10],  # Apenas 10 para teste
        img_dir='train/images',
        lbl_dir='train/labels',
        target_classes=[1, 2],
        target_size=(512, 512),
        transform=get_training_augmentation(),
        is_training=True
    )
    
    print(f"✓ Dataset criado com {len(dataset)} amostras")
    
    # Testar carregamento
    print("\n📊 Testando carregamento de batch...")
    img, mask = dataset[0]
    
    print(f"  Imagem shape: {img.shape} (C, H, W)")
    print(f"  Imagem dtype: {img.dtype}")
    print(f"  Imagem range: [{img.min():.3f}, {img.max():.3f}]")
    
    print(f"  Máscara shape: {mask.shape} (C, H, W)")
    print(f"  Máscara dtype: {mask.dtype}")
    print(f"  Máscara values: {mask.unique()}")
    print(f"  HE pixels: {mask[0].sum().item():.0f}")
    print(f"  EX pixels: {mask[1].sum().item():.0f}")
    
    # Visualizar
    print("\n📸 Gerando visualização de teste...")
    
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    
    # Desnormalizar imagem para visualização
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_vis = img * std + mean
    img_vis = img_vis.permute(1, 2, 0).numpy()
    img_vis = np.clip(img_vis, 0, 1)
    
    axes[0].imshow(img_vis)
    axes[0].set_title("Imagem")
    axes[0].axis('off')
    
    axes[1].imshow(img_vis)
    axes[1].imshow(mask[0].numpy(), alpha=0.5, cmap='Reds')
    axes[1].set_title(f"HE ({mask[0].sum():.0f} px)")
    axes[1].axis('off')
    
    axes[2].imshow(img_vis)
    axes[2].imshow(mask[1].numpy(), alpha=0.5, cmap='Blues')
    axes[2].set_title(f"EX ({mask[1].sum():.0f} px)")
    axes[2].axis('off')
    
    axes[3].imshow(img_vis)
    combined = np.zeros((*mask.shape[1:], 3))
    combined[:, :, 0] = mask[0].numpy()
    combined[:, :, 2] = mask[1].numpy()
    axes[3].imshow(combined, alpha=0.5)
    axes[3].set_title("HE + EX")
    axes[3].axis('off')
    
    plt.tight_layout()
    plt.savefig('dataset_test_sample.png', dpi=120, bbox_inches='tight')
    print("✓ Salvo: dataset_test_sample.png")
    
    print("\n" + "=" * 80)
    print("✅ DATASET FUNCIONANDO CORRETAMENTE!")
    print("=" * 80)
