# U-Net para Segmentação de Hemorragias e Exudatos - FGADR

## 📋 Visão Geral

Pipeline completo para treinamento de U-Net para segmentação pixel-wise de **Hemorragias (HE)** e **Exudatos Duros (EX)** em imagens de retina do dataset FGADR.

### Estrutura do Projeto

```
.
├── train/
│   ├── images/          # Imagens de retina (512x512)
│   └── labels/          # Anotações YOLO-seg (.txt)
├── splits/
│   ├── train.txt        # 1,465 patches (228 exames)
│   ├── val.txt          # 309 patches (49 exames)
│   └── test.txt         # 355 patches (50 exames)
├── dataset.py           # PyTorch Dataset + augmentations
├── model.py             # U-Net + loss functions
├── train.py             # Script de treinamento
├── evaluate.py          # Script de avaliação
└── requirements.txt     # Dependências
```

## 🚀 Setup

### 1. Instalar Dependências

```bash
# Criar ambiente virtual (recomendado)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows

# Instalar pacotes
pip install -r requirements.txt
```

### 2. Verificar Dataset

```bash
# Testar carregamento do dataset
python dataset.py

# Deve gerar: dataset_test_sample.png
```

### 3. Testar Modelo

```bash
# Verificar criação do modelo e loss functions
python model.py
```

## 🏋️ Treinamento

### Iniciar Treinamento

```bash
python train.py
```

### Configuração (em `train.py`)

```python
CONFIG = {
    # Modelo
    'encoder_name': 'resnet34',        # Backbone: resnet34, resnet50, efficientnet-b0
    'encoder_weights': 'imagenet',     # Pesos pré-treinados
    
    # Treinamento
    'batch_size': 8,                   # Ajustar conforme GPU
    'num_epochs': 100,
    'learning_rate': 1e-4,
    'patience': 15,                    # Early stopping
    
    # Loss
    'dice_weight': 0.5,                # DiceBCE = 0.5*Dice + 0.5*BCE
}
```

### Monitoramento

```bash
# Em outra janela do terminal
tensorboard --logdir runs
# Abrir: http://localhost:6006
```

### Saídas

```
checkpoints/
└── unet_resnet34_YYYYMMDD_HHMMSS/
    ├── best_model.pth              # Melhor modelo (val dice)
    ├── checkpoint_epoch_N.pth      # Checkpoints por época
    └── ...

runs/
└── unet_resnet34_YYYYMMDD_HHMMSS/  # Logs TensorBoard

configs/
└── unet_resnet34_YYYYMMDD_HHMMSS.json  # Config salva
```

## 📊 Avaliação

### Avaliar Modelo Treinado

```bash
# Editar checkpoint_path em evaluate.py
# Depois executar:
python evaluate.py
```

### Saídas da Avaliação

```
evaluation_results/
├── test_results.json           # Métricas agregadas
├── patch_results.json          # Resultados por patch
└── visualizations/
    ├── prediction_001.png      # Visualizações GT vs Pred
    ├── prediction_002.png
    └── ...
```

### Métricas Reportadas

- **Dice Coefficient** (HE, EX, Média)
  - Mean ± Std
  - Median
  - Min/Max
  
- **IoU Score** (HE, EX)
  - Mean ± Std

## 🔧 Customizações

### Alterar Arquitetura

```python
# Em train.py ou model.py
model = create_unet(
    encoder_name='efficientnet-b3',  # resnet50, efficientnet-b0, etc.
    encoder_weights='imagenet',
    in_channels=3,
    classes=2,
    activation=None
)
```

### Alterar Loss Function

```python
# Em train.py
from model import DiceLoss, FocalLoss

# Opção 1: Só Dice
criterion = DiceLoss(smooth=1.0)

# Opção 2: DiceBCE (padrão)
criterion = DiceBCELoss(dice_weight=0.5)

# Opção 3: Focal Loss
criterion = FocalLoss(alpha=0.25, gamma=2.0)
```

### Ajustar Augmentations

```python
# Em dataset.py -> get_training_augmentation()
return A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    # Adicionar mais transformações...
])
```

## 📈 Baseline Esperado

Baseado no artigo e análise do dataset:

| Métrica | Esperado |
|---------|----------|
| Dice HE | ~0.65-0.75 |
| Dice EX | ~0.70-0.80 |
| IoU HE  | ~0.55-0.65 |
| IoU EX  | ~0.60-0.70 |

**Nota:** Valores dependem de arquitetura, augmentations e qualidade das anotações.

## 🐛 Troubleshooting

### Out of Memory (OOM)

```python
# Reduzir batch_size em train.py
'batch_size': 4,  # Ou 2

# Ou reduzir target_size
'target_size': (256, 256),  # Ao invés de (512, 512)
```

### Treinamento Instável

```python
# Reduzir learning rate
'learning_rate': 5e-5,  # Ao invés de 1e-4

# Aumentar dice_weight
'dice_weight': 0.7,  # Mais foco na Dice
```

### Validação Não Melhora

```python
# Aumentar augmentations
# Reduzir model capacity (encoder menor)
'encoder_name': 'resnet18',

# Verificar se há overfitting (train dice >> val dice)
```

## 📚 Arquivos Auxiliares

### Análise Prévia do Dataset

- `dataset_analysis_report.py` - Análise completa
- `prepare_unet_data.py` - Preparação e visualizações
- `best_patches_for_viz.txt` - Patches com mais lesões
- `DIAGNOSTICO_VISUALIZACOES.md` - Análise de qualidade

### Documentação

- `ANALISE_REPLICACAO.md` - Comparação com artigo
- `RESULTADO_PREPARACAO.md` - Estatísticas dos splits

## 💡 Próximos Passos

1. **Experimentos Comparativos**
   - [ ] Testar diferentes backbones (ResNet34/50, EfficientNet)
   - [ ] Comparar loss functions (Dice, DiceBCE, Focal)
   - [ ] Avaliar impacto de augmentations

2. **Otimizações**
   - [ ] Mixed precision training (AMP)
   - [ ] Gradient accumulation para batches maiores
   - [ ] Test-time augmentation (TTA)

3. **Análise de Resultados**
   - [ ] Curvas de aprendizado
   - [ ] Análise de erros (falsos positivos/negativos)
   - [ ] Comparação com artigo original

## 📧 Suporte

Para dúvidas ou problemas:
1. Verificar logs do TensorBoard
2. Revisar `evaluation_results/patch_results.json` para patches problemáticos
3. Gerar novas visualizações com `prepare_unet_data.py`

---

**Dataset:** FGADR (Kaggle)  
**Classes:** HE (Hemorrhages) + EX (Hard Exudates)  
**Framework:** PyTorch + segmentation_models_pytorch  
**Data Split:** Por exame (sem leakage)
