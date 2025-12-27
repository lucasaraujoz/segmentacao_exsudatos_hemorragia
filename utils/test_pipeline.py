"""
Teste Rápido - Verificar se pipeline completo funciona
======================================================
Treina por apenas 2 épocas com batch pequeno
"""

import os
import sys
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'  # Melhor debug

print("=" * 80)
print("🧪 TESTE RÁPIDO DO PIPELINE")
print("=" * 80)

# Imports
print("\n1️⃣  Importando módulos...")
try:
    import torch
    from dataset import FGADRSegmentationDataset, get_training_augmentation, get_validation_augmentation
    from model import create_unet, DiceBCELoss, dice_coefficient, iou_score
    from torch.utils.data import DataLoader
    print("✓ Imports OK")
except Exception as e:
    print(f"❌ Erro nos imports: {e}")
    sys.exit(1)

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n2️⃣  Device: {device}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# Dataset
print("\n3️⃣  Carregando dataset...")
try:
    with open('splits/train.txt') as f:
        train_patches = [line.strip() for line in f][:50]  # Apenas 50 patches
    
    with open('splits/val.txt') as f:
        val_patches = [line.strip() for line in f][:20]  # Apenas 20 patches
    
    print(f"   Train: {len(train_patches)} patches")
    print(f"   Val: {len(val_patches)} patches")
    
    train_dataset = FGADRSegmentationDataset(
        train_patches,
        'train/images',
        'train/labels',
        target_classes=[1, 2],
        target_size=(512, 512),
        transform=get_training_augmentation((512, 512)),
        is_training=True
    )
    
    val_dataset = FGADRSegmentationDataset(
        val_patches,
        'train/images',
        'train/labels',
        target_classes=[1, 2],
        target_size=(512, 512),
        transform=get_validation_augmentation((512, 512)),
        is_training=False
    )
    
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=0)
    
    print(f"✓ Dataset criado")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
except Exception as e:
    print(f"❌ Erro no dataset: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Modelo
print("\n4️⃣  Criando modelo...")
try:
    model = create_unet(
        encoder_name='resnet34',
        encoder_weights='imagenet',
        in_channels=3,
        classes=2,
        activation=None
    )
    model = model.to(device)
    print(f"✓ Modelo criado")
    
    # Testar forward pass
    images, masks = next(iter(train_loader))
    images = images.to(device)
    masks = masks.to(device)
    
    outputs = model(images)
    print(f"   Input: {images.shape}")
    print(f"   Output: {outputs.shape}")
    print(f"   Masks: {masks.shape}")
except Exception as e:
    print(f"❌ Erro no modelo: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Loss e Optimizer
print("\n5️⃣  Configurando loss e optimizer...")
try:
    criterion = DiceBCELoss(dice_weight=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    # Testar loss
    loss = criterion(outputs, masks)
    print(f"✓ Loss calculada: {loss.item():.4f}")
except Exception as e:
    print(f"❌ Erro na loss: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Treinar 2 épocas
print("\n6️⃣  Treinando 2 épocas de teste...")
try:
    for epoch in range(2):
        model.train()
        train_loss = 0.0
        
        for batch_idx, (images, masks) in enumerate(train_loader):
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
            if batch_idx == 0:
                print(f"   Época {epoch+1}/2, Batch 1: loss={loss.item():.4f}")
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validação
        model.eval()
        val_loss = 0.0
        val_dice_he = 0.0
        val_dice_ex = 0.0
        
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                
                dice = dice_coefficient(outputs, masks)
                val_dice_he += dice[0].item()
                val_dice_ex += dice[1].item()
        
        avg_val_loss = val_loss / len(val_loader)
        avg_dice_he = val_dice_he / len(val_loader)
        avg_dice_ex = val_dice_ex / len(val_loader)
        
        print(f"   ✓ Época {epoch+1}/2 completa:")
        print(f"      Train Loss: {avg_train_loss:.4f}")
        print(f"      Val Loss: {avg_val_loss:.4f}")
        print(f"      Val Dice HE: {avg_dice_he:.4f}, EX: {avg_dice_ex:.4f}")
    
    print("\n✅ Treino de teste concluído com sucesso!")
    
except Exception as e:
    print(f"❌ Erro no treino: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Salvar checkpoint de teste
print("\n7️⃣  Testando salvamento de checkpoint...")
try:
    checkpoint = {
        'epoch': 2,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }
    torch.save(checkpoint, 'test_checkpoint.pth')
    print("✓ Checkpoint salvo: test_checkpoint.pth")
    
    # Testar carregamento
    loaded = torch.load('test_checkpoint.pth', map_location=device)
    print(f"✓ Checkpoint carregado, época: {loaded['epoch']}")
    
    # Limpar
    os.remove('test_checkpoint.pth')
    print("✓ Checkpoint de teste removido")
except Exception as e:
    print(f"❌ Erro no checkpoint: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 80)
print("🎉 TODOS OS TESTES PASSARAM!")
print("=" * 80)
print("\n✅ Pipeline completo funcionando!")
print("✅ Dataset carrega corretamente")
print("✅ Modelo faz forward/backward")
print("✅ Loss functions funcionam")
print("✅ Métricas calculam corretamente")
print("✅ Checkpoint salva/carrega")
print("\nPronto para treino real! 🚀")
