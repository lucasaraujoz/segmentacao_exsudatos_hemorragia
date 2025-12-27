# 📖 Como Usar - Guia Completo

## 🎯 Cenários de Uso

### 1. Rodar Experimento Completo (Recomendado)

**Use quando:** Você quer treinar um modelo do zero e obter todos os resultados.

```bash
# Experimento básico
python run_experiment.py --epochs 100

# Customizado
python run_experiment.py \
  --epochs 150 \
  --encoder resnet50 \
  --dice-weight 0.7 \
  --batch-size 16 \
  --lr 1e-4 \
  --experiment-name meu_experimento
```

**O que acontece:**
1. ✅ Treina modelo por N épocas
2. ✅ Valida a cada época
3. ✅ Salva apenas o melhor checkpoint
4. ✅ Avalia no conjunto de teste
5. ✅ Gera visualizações (20 amostras)
6. ✅ Salva relatório completo (JSON + MD)

**Saída:**
```
checkpoints/unet_resnet50_20241227_150000/
└── best_model.pth                          # ← ÚNICO checkpoint salvo

experiments/unet_resnet50_20241227_150000.json  # Relatório JSON
experiments/unet_resnet50_20241227_150000.md    # Relatório Markdown

runs/unet_resnet50_20241227_150000/         # TensorBoard logs

evaluation_results/
├── test_results.json
├── patch_results.json
└── visualizations/
    ├── prediction_001.png
    ├── ...
    └── prediction_020.png
```

---

### 2. Avaliar Modelo Já Treinado

**Use quando:** Você já tem um modelo treinado e quer avaliar novamente.

```bash
python run_experiment.py \
  --skip-train \
  --checkpoint checkpoints/unet_resnet34_20251227_024307/best_model.pth
```

**O que acontece:**
1. ❌ Pula treinamento
2. ✅ Carrega checkpoint especificado
3. ✅ Avalia no conjunto de teste
4. ✅ Gera visualizações
5. ✅ Salva relatório

---

### 3. Treinar Apenas (Sem Avaliar)

**Use quando:** Você quer apenas treinar o modelo (debugging, testes rápidos).

```bash
python train.py
```

**O que acontece:**
- Treina modelo com configuração padrão
- Salva checkpoints em `checkpoints/`
- Logs em `runs/`
- **NÃO** avalia no teste automaticamente

---

### 4. Avaliar Apenas (Sem Treinar)

**Use quando:** Você quer avaliar um modelo sem passar pelo run_experiment.py.

```bash
python evaluate.py
```

**Antes de rodar:**
Edite `evaluate.py` linha ~276 para apontar para o checkpoint correto:

```python
'checkpoint_path': 'checkpoints/SEU_EXPERIMENTO/best_model.pth',
```

---

## 🔧 Opções Avançadas

### Encoders Disponíveis

```python
resnet34        # Rápido, 24M parâmetros (baseline)
resnet50        # Médio, ~35M parâmetros
efficientnet-b3 # Eficiente, ~12M parâmetros
efficientnet-b4 # Maior, ~19M parâmetros
```

### Loss Functions

```python
dicebce         # DiceBCE (padrão, recomendado)
dice            # Apenas Dice Loss
focal           # Focal Loss (para desbalanceamento)
```

### Ajuste de Hiperparâmetros

```bash
# Mais épocas = melhor convergência
--epochs 200

# Encoder maior = mais capacidade
--encoder resnet50

# Mais foco no Dice = melhor métrica
--dice-weight 0.8

# Batch maior = treino mais rápido (requer mais VRAM)
--batch-size 16

# Learning rate menor = convergência mais estável
--lr 5e-5

# Patience maior = mais chances de recuperação
--patience 20
```

---

## 📊 Monitorando o Treinamento

### Via Terminal

O treino imprime métricas a cada época:

```
Época 1/100
  Train - Loss: 0.4174, Dice: 0.4774
  Val   - Loss: 0.3964, Dice: 0.4774 (HE: 0.4425, EX: 0.5122)
  LR: 0.000100
  ✨ Novo melhor modelo! Dice: 0.4774
```

### Via TensorBoard

Em outro terminal:

```bash
tensorboard --logdir runs/
```

Acesse: `http://localhost:6006`

**Métricas disponíveis:**
- Loss (train/val)
- Dice (HE, EX, Mean)
- IoU (HE, EX)
- Learning Rate

---

## 📁 Entendendo os Arquivos Gerados

### Checkpoints

```
checkpoints/unet_resnet34_20251227_024307/
└── best_model.pth    # ← APENAS o melhor modelo (economiza espaço)
```

**Conteúdo do .pth:**
```python
{
    'epoch': 9,
    'model_state_dict': {...},
    'optimizer_state_dict': {...},
    'scheduler_state_dict': {...},
    'best_val_dice': 0.4774,
}
```

### Relatórios

**JSON** (`experiments/experimento.json`):
- Máquina-legível
- Fácil de comparar experimentos
- Pode ser carregado em scripts

**Markdown** (`experiments/experimento.md`):
- Humano-legível
- Pronto para documentação
- Inclui tabelas e formatação

---

## 🚀 Fluxo de Trabalho Recomendado

### 1️⃣ Baseline (10 épocas)

```bash
python run_experiment.py --epochs 10 --experiment-name baseline_10ep
```

**Objetivo:** Verificar se tudo funciona, ~5-10 min.

### 2️⃣ Experimento Curto (50 épocas)

```bash
python run_experiment.py --epochs 50 --experiment-name exp_50ep
```

**Objetivo:** Ver convergência parcial, ~30-40 min.

### 3️⃣ Experimento Completo (100-200 épocas)

```bash
python run_experiment.py \
  --epochs 150 \
  --encoder resnet50 \
  --dice-weight 0.7 \
  --experiment-name exp_final_resnet50
```

**Objetivo:** Melhor performance possível, ~2-3h.

### 4️⃣ Comparar Resultados

```bash
# Listar experimentos
ls -lh experiments/

# Ver relatório
cat experiments/exp_final_resnet50.md

# Comparar JSONs
python -c "
import json
for exp in ['baseline_10ep', 'exp_50ep', 'exp_final_resnet50']:
    with open(f'experiments/unet_*{exp}*.json') as f:
        data = json.load(f)
        print(f'{exp}: Test Dice = {data[\"test\"][\"dice_mean\"][\"mean\"]:.4f}')
"
```

---

## 🐛 Troubleshooting

### Erro: Out of Memory (OOM)

```bash
# Reduzir batch size
python run_experiment.py --batch-size 4

# Ou usar encoder menor
python run_experiment.py --encoder resnet34
```

### Erro: Checkpoint não encontrado

```bash
# Verificar checkpoints disponíveis
ls -lh checkpoints/*/best_model.pth

# Usar caminho correto
python run_experiment.py --skip-train --checkpoint checkpoints/unet_resnet34_XXXXXX/best_model.pth
```

### Treinamento não melhora

```bash
# Aumentar épocas
--epochs 200

# Ajustar loss weight
--dice-weight 0.8

# Tentar learning rate menor
--lr 5e-5
```

---

## 📈 Métricas Esperadas

### Baseline (10 épocas)
- Val Dice: ~0.45-0.50
- Test Dice: ~0.40-0.45

### Treinamento Completo (100+ épocas)
- Val Dice: ~0.60-0.70
- Test Dice: ~0.55-0.65

### Estado da Arte
- Val Dice: ~0.75-0.85
- Test Dice: ~0.70-0.80

**Observação:** EX tipicamente tem Dice ~10-15% maior que HE.

---

## 💡 Dicas

1. **Sempre use nomes descritivos:**
   ```bash
   --experiment-name resnet50_150ep_dice07
   ```

2. **Monitore no TensorBoard em paralelo:**
   ```bash
   # Terminal 1
   python run_experiment.py --epochs 100
   
   # Terminal 2
   tensorboard --logdir runs/
   ```

3. **Salve os relatórios:**
   ```bash
   # Commit no git após cada experimento
   git add experiments/*.json experiments/*.md
   git commit -m "Experimento: resnet50_150ep - Dice 0.65"
   ```

4. **Compare múltiplos experimentos:**
   ```bash
   # Ver todos os resultados
   grep "Test Dice" experiments/*.md
   ```

---

**Próximo:** Ver [EXPERIMENTOS.md](EXPERIMENTOS.md) para template de documentação.
