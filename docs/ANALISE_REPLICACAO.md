# Análise do Dataset FGADR para Replicação do Artigo
## Agente FGADR-U-Net Analyst

**Data:** 27 de Dezembro de 2025  
**Dataset:** FGADR (versão Kaggle)  
**Objetivo:** Replicar modelo U-Net para segmentação de HE e EX

---

## 📊 Resumo Executivo

### Seu Dataset (Após Análise Completa)

| Métrica | Valor |
|---------|-------|
| **Total de patches** | 2.289 |
| **Patches com HE ou EX** | 1.705 (74,5%) |
| **Patches apenas HE** | 720 |
| **Patches apenas EX** | 384 |
| **Patches HE + EX** | 601 |
| **Exames únicos** | 383 |
| **Exames com HE ou EX** | 327 (85,4%) |

### Classes do Dataset

| Classe | Nome | Anotações | Patches |
|--------|------|-----------|---------|
| 0 | MA (Microaneurysms) | 5.897 | 1.392 |
| 1 | **HE (Hemorrhages)** | **5.165** | **1.321** |
| 2 | **EX (Hard Exudates)** | **13.787** | **985** |
| 3 | SE (Soft Exudates) | 820 | 315 |

---

## ✅ Sanity Checks Realizados

### 1. Consistência Image ↔ Label
- ✅ **2.289 imagens** com labels correspondentes
- ✅ **0 imagens órfãs** (sem label)
- ✅ **0 labels órfãos** (sem imagem)
- ✅ **1 patch vazio** apenas (negligível)

### 2. Formato de Anotações
- ✅ Formato **YOLO-seg** confirmado (polígonos normalizados)
- ✅ Estrutura: `classe x1 y1 x2 y2 ... xn yn`
- ✅ Coordenadas normalizadas (0.0 - 1.0)

### 3. Distribuição Espacial
- ✅ Patches por exame: média **5,98** (min: 1, max: 12)
- ✅ Distribuição razoável para split por exame

---

## 🎯 Comparação com Artigos

### Contexto Importante

⚠️ **Artigos de referência geralmente usam APENAS classes HE e EX**

Se o artigo que você está replicando reporta números diferentes:

1. **Versão do dataset**: Pode ser versão privada vs. Kaggle pública
2. **Filtros aplicados**: Artigos frequentemente excluem MA e SE
3. **Contagem**: Verifique se é por **patch** ou por **exame**
4. **Pré-processamento**: Patches de baixa qualidade podem ser removidos

### Justificativa Metodológica Defensável

Quando escrever sua metodologia:

```
"Utilizamos a versão pública do dataset FGADR (Kaggle), filtrando 
patches contendo apenas as classes HE (Hemorrhages) e EX (Hard Exudates), 
resultando em 1.705 patches de 327 exames únicos. A contagem difere de 
[ARTIGO] devido à versão do dataset e critérios de inclusão específicos."
```

---

## 🏗️ Recomendações para U-Net

### 1. Arquitetura Sugerida

**Opção A: U-Net Multicanal (RECOMENDADO)**
- 2 canais de saída: [HE, EX]
- Permite análise separada de cada lesão
- Melhor para interpretação clínica

**Opção B: U-Net Binária**
- 1 canal de saída: [HE ∪ EX]
- Mais simples, menor overfitting
- Útil para detecção geral

### 2. Loss Function

```python
# Recomendação: Dice + BCE
loss = DiceLoss() + BinaryCrossEntropy()

# Ou para desbalanceamento severo:
loss = FocalLoss(alpha=0.25, gamma=2.0)
```

**Justificativa:**
- Dice Loss: Melhor para pequenas lesões (HE/EX são pequenas)
- BCE: Balanceamento pixel-wise
- Focal: Se fundo >> lesões (desbalanceamento)

### 3. Split de Dados ⚠️ CRÍTICO

**SEMPRE fazer split por EXAME, não por patch!**

```python
# ❌ ERRADO (data leakage)
train_test_split(patches)

# ✅ CORRETO
unique_exams = get_unique_exams(patches)
train_exams, test_exams = train_test_split(unique_exams)
train_patches = [p for p in patches if get_exam_id(p) in train_exams]
```

**Split sugerido:**
- Train: 70% (~268 exames)
- Val: 15% (~57 exames)
- Test: 15% (~57 exames)

### 4. Preparação de Máscaras

```python
# Conversão: Polígonos YOLO → Máscaras Rasterizadas

def yolo_to_mask(label_path, img_shape, classes=[1, 2]):
    """
    Args:
        label_path: path to .txt YOLO label
        img_shape: (H, W) of target image
        classes: [1, 2] for HE, EX
    Returns:
        mask: (H, W, 2) onde mask[:,:,0]=HE, mask[:,:,1]=EX
    """
    mask = np.zeros((img_shape[0], img_shape[1], len(classes)))
    
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            cls = int(parts[0])
            
            if cls not in classes:
                continue
            
            coords = np.array(parts[1:], dtype=float)
            coords = coords.reshape(-1, 2)
            
            # Desnormalizar
            coords[:, 0] *= img_shape[1]  # x
            coords[:, 1] *= img_shape[0]  # y
            
            # Rasterizar
            channel = classes.index(cls)
            cv2.fillPoly(mask[:,:,channel], [coords.astype(int)], 1)
    
    return mask
```

### 5. Data Augmentation

```python
augmentation = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.CLAHE(p=0.3),  # Melhora contraste em retina
])
```

### 6. Normalização

```python
# Opção 1: Normalização ImageNet (se usar encoder pré-treinado)
normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)

# Opção 2: Normalização por dataset
mean = [R_mean, G_mean, B_mean]  # calcular do train set
std = [R_std, G_std, B_std]
```

### 7. Métricas de Avaliação

```python
# Métricas recomendadas
metrics = {
    'dice_he': DiceScore(channel=0),
    'dice_ex': DiceScore(channel=1),
    'iou_he': IoU(channel=0),
    'iou_ex': IoU(channel=1),
    'pixel_accuracy': PixelAccuracy(),
    'precision_he': Precision(channel=0),
    'recall_he': Recall(channel=0),
}
```

---

## 🚨 Pontos Críticos (Não Pule!)

### 1. Split por Exame
❌ **Não faça:** `train_test_split(patches)`  
✅ **Faça:** Split nos IDs de exame primeiro

**Por quê?** Um exame tem ~6 patches. Se patches do mesmo exame vão para train e test, o modelo "vê" o exame no treino → data leakage → métricas infladas.

### 2. Filtrar Classes
Se o artigo usa só HE/EX, você também deve:
```python
# Ao carregar labels
classes_to_use = [1, 2]  # HE, EX
```

### 3. Balanceamento de Pixels

⚠️ HE e EX são **pequenas lesões** (< 5% dos pixels)

**Soluções:**
1. Loss ponderada por classe
2. Dice Loss (invariante a desbalanceamento)
3. Focal Loss
4. Sample weighting (patches com lesão têm peso maior)

### 4. Tamanho de Entrada

**Original FGADR:** 640x640 (aproximadamente)

**Opções:**
- Manter 640x640 (mais memória, mais detalhe)
- Redimensionar 512x512 (compromisso)
- Redimensionar 256x256 (rápido, perde detalhe)

**Recomendação:** 512x512 com batch size 8-16

---

## 📋 Próximos Passos (Checklist)

- [ ] **1. Preparação de Dados**
  - [ ] Implementar conversão polígonos → máscaras
  - [ ] Criar split por exame (70/15/15)
  - [ ] Salvar splits em CSVs (train_exams.txt, val_exams.txt, test_exams.txt)
  - [ ] Visualizar 10-20 amostras de máscaras (sanity check visual)

- [ ] **2. Dataset Class**
  - [ ] Criar PyTorch Dataset para carregar image + mask
  - [ ] Implementar augmentation pipeline
  - [ ] Testar DataLoader (verificar shapes, valores)

- [ ] **3. Modelo**
  - [ ] Definir arquitetura U-Net (2 canais)
  - [ ] Escolher encoder (ResNet34, EfficientNet, etc.)
  - [ ] Implementar loss (Dice + BCE)

- [ ] **4. Treino**
  - [ ] Configurar hiperparâmetros (lr, batch_size, epochs)
  - [ ] Implementar early stopping
  - [ ] Logging (TensorBoard / Weights & Biases)
  - [ ] Checkpoint saving

- [ ] **5. Avaliação**
  - [ ] Calcular Dice/IoU no test set
  - [ ] Visualizar predições (overlay em imagens)
  - [ ] Análise de erros (falsos positivos/negativos)
  - [ ] Comparar com métricas do artigo

---

## 📄 Template de Metodologia (para seu artigo/relatório)

```markdown
### Dataset

Utilizamos o dataset FGADR (Fundus Grading for Diabetic Retinopathy) 
na versão pública disponibilizada no Kaggle. O dataset contém 2.289 
patches de imagens de fundo de olho de 383 exames únicos, anotados 
com polígonos em formato YOLO-seg.

Focamos nas classes HE (Hemorrhages) e EX (Hard Exudates), resultando 
em 1.705 patches de 327 exames com pelo menos uma dessas lesões. A 
distribuição foi:
- Patches apenas HE: 720
- Patches apenas EX: 384
- Patches HE + EX: 601

### Split de Dados

Para evitar data leakage, realizamos o split no nível de exame 
(não patch), resultando em:
- Train: 268 exames (~1.600 patches)
- Val: 57 exames (~340 patches)
- Test: 57 exames (~340 patches)

### Pré-processamento

1. Conversão de polígonos YOLO para máscaras binárias (512×512)
2. Normalização RGB por canal
3. Data augmentation: flip, rotação, brilho/contraste, CLAHE

### Modelo

U-Net com encoder ResNet34 pré-treinado (ImageNet), 2 canais de 
saída (HE, EX). Função de perda: Dice Loss + Binary Cross-Entropy.

### Métricas

Avaliação no test set usando Dice Score e IoU por classe.
```

---

## 🆘 Troubleshooting Comum

### "Meu Dice Score é muito baixo (<0.3)"
- Verifique se máscaras foram geradas corretamente (visualize!)
- Verifique se loss está diminuindo
- Tente Dice Loss pura (sem BCE)
- Aumente learning rate (ex: 1e-3 → 1e-2)
- Reduza complexidade (menos camadas)

### "Modelo só prediz background"
- Desbalanceamento severo → use Focal Loss
- Aumente peso da classe positiva
- Verifique se máscaras têm pixels positivos
- Tente sample weighting

### "Overfitting rápido"
- Aumente augmentation
- Adicione dropout
- Reduza capacidade do modelo
- Mais dados (cross-validation?)

### "Métricas diferentes do artigo"
- Versão do dataset pode ser diferente
- Verifique se split foi por exame
- Verifique resolução de entrada
- Compare hiperparâmetros

---

## 📞 Contato

Se precisar de ajuda específica:
1. Verifique os scripts gerados (`dataset_analysis_report.py`)
2. Consulte o JSON de estatísticas (`dataset_stats.json`)
3. Rode os sanity checks antes de treinar

**Lembre-se:** Replicar um artigo é difícil. Pequenas diferenças são esperadas!

---

**Gerado por:** Agente FGADR-U-Net Analyst  
**Data:** 27/12/2025
