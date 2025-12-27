# Comandos Úteis - U-Net FGADR

## 🚀 Quick Start

```bash
# Método 1: Script automatizado
./quick_start.sh

# Método 2: Passo a passo
python dataset.py          # Testar dataset
python model.py            # Testar modelo
python train.py            # Treinar
python evaluate.py         # Avaliar
```

---

## 📦 Setup Inicial

```bash
# Criar ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Instalar dependências
pip install -r requirements.txt

# Verificar instalação PyTorch
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

---

## 🔍 Análise de Dados

```bash
# Análise completa do dataset
python dataset_analysis_report.py

# Preparação + visualizações
python prepare_unet_data.py

# Verificar splits
wc -l splits/*.txt
```

---

## 🏋️ Treinamento

```bash
# Treinamento padrão
python train.py

# Com nohup (background)
nohup python train.py > training.log 2>&1 &

# Monitorar em tempo real
tail -f training.log

# TensorBoard
tensorboard --logdir runs --port 6006
# Abrir: http://localhost:6006
```

### Modificar Configuração

Editar `train.py` no bloco `CONFIG`:

```python
CONFIG = {
    'batch_size': 16,           # Ajustar conforme GPU
    'num_epochs': 200,          # Mais épocas
    'learning_rate': 5e-5,      # LR menor
    'encoder_name': 'resnet50', # Encoder maior
    # ...
}
```

---

## 📊 Avaliação

```bash
# Avaliar modelo treinado
python evaluate.py

# Ver resultados
cat evaluation_results/test_results.json

# Contar visualizações geradas
ls evaluation_results/visualizations/*.png | wc -l
```

### Editar Checkpoint para Avaliar

Em `evaluate.py`, linha ~280:

```python
CONFIG = {
    'checkpoint_path': 'checkpoints/unet_resnet34_20241220_153045/best_model.pth',
    # ...
}
```

---

## 🔧 Debugging

### Verificar GPU

```bash
# Info da GPU
nvidia-smi

# Monitorar uso contínuo
watch -n 1 nvidia-smi

# PyTorch vê GPU?
python -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU')"
```

### Verificar Dataset

```bash
# Quantidade de arquivos
ls train/images/*.jpg | wc -l
ls train/labels/*.txt | wc -l

# Exemplo de label
head -n 3 train/labels/100_2.txt

# Verificar se splits existem
ls -lh splits/
```

### Verificar Checkpoints

```bash
# Listar experimentos
ls -lh checkpoints/

# Ver detalhes de um checkpoint
python -c "import torch; ckpt = torch.load('checkpoints/XXX/best_model.pth', map_location='cpu'); print(f\"Epoch: {ckpt['epoch']}, Dice: {ckpt['best_val_dice']:.4f}\")"
```

### Limpar Outputs

```bash
# Remover checkpoints antigos
rm -rf checkpoints/unet_resnet34_OLD/

# Limpar logs TensorBoard
rm -rf runs/unet_resnet34_OLD/

# Limpar visualizações
rm -rf evaluation_results/
```

---

## 📈 Análise de Resultados

### TensorBoard

```bash
# Iniciar TensorBoard
tensorboard --logdir runs

# Comparar múltiplos experimentos
tensorboard --logdir_spec exp1:runs/unet_resnet34_exp1,exp2:runs/unet_resnet50_exp2
```

### Parse de Métricas

```bash
# Extrair melhores resultados
python << END
import json
with open('evaluation_results/test_results.json') as f:
    r = json.load(f)
print(f"Dice HE: {r['dice_he']['mean']:.4f}")
print(f"Dice EX: {r['dice_ex']['mean']:.4f}")
print(f"Dice Mean: {r['dice_mean']['mean']:.4f}")
END
```

### Ranking de Patches

```python
# Script para encontrar piores/melhores predições
import json
import numpy as np

with open('evaluation_results/patch_results.json') as f:
    patches = json.load(f)

# Ordenar por Dice HE
patches_sorted = sorted(patches, key=lambda x: x['dice_he'])

print("5 piores HE:")
for p in patches_sorted[:5]:
    print(f"  Batch {p['batch']} idx {p['idx']}: Dice={p['dice_he']:.3f}")

print("\n5 melhores HE:")
for p in patches_sorted[-5:]:
    print(f"  Batch {p['batch']} idx {p['idx']}: Dice={p['dice_he']:.3f}")
```

---

## 🧪 Experimentos Rápidos

### Testar Modelo Pequeno

```python
# Em train.py
CONFIG = {
    'encoder_name': 'resnet18',  # Menor
    'batch_size': 4,
    'num_epochs': 10,
    'patience': 5,
}
```

### Testar Overfitting

```python
# Usar apenas 10 patches
with open('splits/train.txt') as f:
    train_patches = [line.strip() for line in f][:10]
```

### Testar Loss Function

```python
# Em train.py
from model import DiceLoss, FocalLoss

criterion = FocalLoss(alpha=0.25, gamma=2.0)
# ou
criterion = DiceLoss(smooth=1.0)
```

---

## 📝 Utilitários

### Criar Novo Experimento

```bash
# Copiar config base
cp configs/unet_resnet34_BASE.json configs/unet_resnet50_exp1.json

# Editar e executar
# (modificar train.py para ler config de arquivo, se desejar)
```

### Backup de Resultados

```bash
# Criar backup
tar -czf backup_$(date +%Y%m%d).tar.gz checkpoints/ evaluation_results/ runs/

# Restaurar
tar -xzf backup_20241220.tar.gz
```

### Converter Checkpoint para ONNX

```python
import torch
from model import create_unet

# Carregar modelo
model = create_unet(encoder_name='resnet34', encoder_weights=None, classes=2)
ckpt = torch.load('checkpoints/XXX/best_model.pth', map_location='cpu')
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

# Exportar
dummy_input = torch.randn(1, 3, 512, 512)
torch.onnx.export(model, dummy_input, 'model.onnx', 
                  input_names=['image'], 
                  output_names=['mask'],
                  dynamic_axes={'image': {0: 'batch'}, 'mask': {0: 'batch'}})
```

---

## 🐛 Troubleshooting Comum

### OOM (Out of Memory)

```bash
# Reduzir batch size
# Reduzir target_size
# Usar gradient accumulation
```

### Convergência Lenta

```bash
# Verificar learning rate
# Verificar normalização dos dados
# Tentar encoder menor
```

### Loss NaN

```bash
# Reduzir learning rate
# Verificar labels (devem ser [0, 1])
# Adicionar gradient clipping
```

### Validação Não Melhora

```bash
# Verificar split (sem leakage?)
# Aumentar augmentation
# Reduzir model capacity (regularização)
```

---

## 📚 Recursos

```bash
# Segmentation Models PyTorch
# https://github.com/qubvel/segmentation_models.pytorch

# Albumentations
# https://albumentations.ai/docs/

# PyTorch Docs
# https://pytorch.org/docs/stable/index.html
```

---

## 💡 Dicas

1. **Sempre salvar config junto com checkpoint**
2. **Usar TensorBoard para debugging visual**
3. **Validar visualizações antes de treino longo**
4. **Fazer experimentos incrementais (não mudar tudo de vez)**
5. **Documentar resultados em EXPERIMENTOS.md**

---

**Última atualização:** 2024-12-20
