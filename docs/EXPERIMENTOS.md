# Guia de Experimentos - U-Net FGADR

## 🎯 Objetivo

Documentar experimentos e resultados para segmentação de HE/EX em imagens de retina.

---

## 📊 Template de Registro de Experimento

### Experimento: [Nome/ID]

**Data:** YYYY-MM-DD  
**Objetivo:** [Descrição breve]

#### Configuração

```yaml
Modelo:
  Architecture: U-Net
  Encoder: resnet34
  Encoder Weights: imagenet
  Classes: 2 (HE, EX)
  
Dataset:
  Train: 1465 patches (228 exams)
  Val: 309 patches (49 exams)
  Test: 355 patches (50 exams)
  Size: 512x512
  
Training:
  Epochs: 100
  Batch Size: 8
  Learning Rate: 1e-4
  Weight Decay: 1e-5
  Loss: DiceBCE (dice_weight=0.5)
  Optimizer: AdamW
  Scheduler: ReduceLROnPlateau (factor=0.5, patience=5)
  Early Stopping: patience=15
  
Augmentation:
  - HorizontalFlip (p=0.5)
  - VerticalFlip (p=0.5)
  - RandomRotate90 (p=0.5)
  - ShiftScaleRotate (p=0.5)
  - RandomBrightnessContrast (p=0.3)
  - CLAHE (p=0.3)
  - HueSaturationValue (p=0.2)
```

#### Resultados

**Treinamento:**
- Épocas executadas: XX
- Melhor época: XX
- Tempo total: XXh XXmin

**Validação (melhor época):**
| Métrica | Valor |
|---------|-------|
| Dice HE | X.XXX |
| Dice EX | X.XXX |
| Dice Média | X.XXX |
| IoU HE | X.XXX |
| IoU EX | X.XXX |

**Teste:**
| Métrica | Mean ± Std | Median | Min | Max |
|---------|-----------|--------|-----|-----|
| Dice HE | X.XXX ± X.XXX | X.XXX | X.XXX | X.XXX |
| Dice EX | X.XXX ± X.XXX | X.XXX | X.XXX | X.XXX |
| IoU HE  | X.XXX ± X.XXX | X.XXX | X.XXX | X.XXX |
| IoU EX  | X.XXX ± X.XXX | X.XXX | X.XXX | X.XXX |

#### Observações

- [ ] Convergência estável?
- [ ] Overfitting detectado?
- [ ] Problemas encontrados?
- [ ] Modificações sugeridas?

#### Checkpoint

```
Path: checkpoints/[experiment_name]/best_model.pth
```

---

## 📈 Comparação de Experimentos

| ID | Encoder | Loss | LR | Batch | Dice HE | Dice EX | Dice Média |
|----|---------|------|----|----|---------|---------|-----------|
| exp_001 | resnet34 | DiceBCE | 1e-4 | 8 | X.XXX | X.XXX | X.XXX |
| exp_002 | resnet50 | DiceBCE | 1e-4 | 8 | X.XXX | X.XXX | X.XXX |
| exp_003 | efficientnet-b0 | Dice | 5e-5 | 16 | X.XXX | X.XXX | X.XXX |

---

## 🔬 Experimentos Planejados

### Baseline
- [x] ResNet34 + DiceBCE + Standard augmentation

### Variações de Arquitetura
- [ ] ResNet50 (mais profundo)
- [ ] EfficientNet-B0 (mais eficiente)
- [ ] EfficientNet-B3 (maior capacidade)

### Variações de Loss
- [ ] Apenas Dice Loss
- [ ] Focal Loss (para lidar com desbalanceamento)
- [ ] DiceBCE com dice_weight=0.7

### Variações de Augmentation
- [ ] Sem CLAHE (comparar impacto)
- [ ] Augmentation mais agressiva
- [ ] Test-Time Augmentation (TTA)

### Otimizações
- [ ] Mixed Precision (AMP)
- [ ] Gradient Accumulation (batch efetivo maior)
- [ ] Learning Rate Finder

---

## 📝 Notas de Desenvolvimento

### Decisões de Design

1. **Split por Exame:** Evitar data leakage (patches do mesmo exame não aparecem em train/val/test)
2. **Classes:** Apenas HE (1) e EX (2) - seguindo artigo de referência
3. **Normalização:** ImageNet stats (compatível com pesos pré-treinados)
4. **CLAHE:** Essencial para imagens de retina (melhora contraste)

### Problemas Conhecidos

1. **Desbalanceamento:** ~40% patches têm <1% lesões
   - Solução: Loss functions robustas (Dice, Focal)
   
2. **Variabilidade:** Lesões variam de 0.06% a 35% dos pixels
   - Solução: Métricas por classe, análise qualitativa

3. **Anotações:** Possíveis inconsistências no FGADR Kaggle
   - Solução: Comparação com literatura, sanity checks

### Melhorias Futuras

- [ ] Ensemble de modelos
- [ ] Post-processing (CRF, morphological ops)
- [ ] Multi-task learning (outras lesões)
- [ ] Attention mechanisms
- [ ] Self-supervised pre-training em retina

---

## 📚 Referências

1. **Dataset:** FGADR - Fine-Grained Annotated Diabetic Retinopathy
2. **Arquitetura:** Segmentation Models PyTorch
3. **Augmentations:** Albumentations para imagens médicas
4. **Loss Functions:** Dice Loss, BCE Loss, Focal Loss

---

## 🎓 Artigo de Referência

**[Nome do Artigo em exudates_hemorragia.pdf]**

Comparação esperada:
- Metodologia similar: HE + EX
- Dataset: FGADR (possível versão diferente)
- Métricas: Dice Coefficient, IoU

**Diferenças conhecidas:**
- Volume de dados: Artigo pode ter usado filtros diferentes
- Versão do FGADR: Kaggle público vs versão privada
- Pré-processamento: Possíveis diferenças em normalização

---

## ✅ Checklist Pré-Treinamento

- [x] Dataset análise completa
- [x] Sanity checks (image-label consistency)
- [x] Split correto (por exame, sem leakage)
- [x] Máscaras rasterizadas corretamente (YOLO → pixels)
- [x] Visualizações validadas (lesões visíveis)
- [x] Classes corretas (HE=1, EX=2)
- [x] Augmentations apropriadas (CLAHE incluído)
- [x] Loss functions testadas
- [x] Modelo carrega corretamente
- [x] DataLoader funcional
- [ ] **PRONTO PARA TREINAR!**

---

**Última atualização:** [DATA]  
**Responsável:** [NOME]
