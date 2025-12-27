# Resumo da Análise do Dataset FGADR

## 📁 Arquivos Gerados

1. **`ANALISE_REPLICACAO.md`** - Documento completo com toda a análise
2. **`dataset_analysis_report.py`** - Script para análise automática
3. **`prepare_unet_data.py`** - Utilidades para preparação dos dados
4. **`dataset_stats.json`** - Estatísticas do dataset (gerado ao rodar o script)

## 🎯 Principais Descobertas

### Seu Dataset (FGADR Kaggle)
- **2.289 patches** totais
- **383 exames únicos** 
- **1.705 patches com HE ou EX** (74,5% do dataset)
- **327 exames com HE ou EX** (85,4% dos exames)

### Distribuição HE/EX
| Categoria | Patches |
|-----------|---------|
| Apenas HE | 720 |
| Apenas EX | 384 |
| HE + EX   | 601 |
| **Total** | **1.705** |

### ✅ Sanity Checks Passaram
- Consistência image↔label: 100%
- Formato YOLO-seg: ✓
- Patches vazios: apenas 1 (negligível)
- Distribuição espacial: adequada para split

## ⚠️ Pontos Críticos para Replicação

### 1. Diferenças com o Artigo
Se o artigo reporta números diferentes, pode ser devido a:
- **Versão do dataset**: Kaggle público vs. versão privada
- **Filtro de classes**: Você tem MA e SE além de HE/EX
- **Contagem**: Patch vs. Exame (seu: 1.705 patches de 327 exames)

### 2. Split CORRETO ⚠️
**NUNCA** faça split direto nos patches!

```python
# ❌ ERRADO (data leakage)
train_test_split(patches)

# ✅ CORRETO
train_exams, test_exams = train_test_split(unique_exams)
```

**Por quê?** Cada exame tem ~6 patches. Se patches do mesmo exame vão para train e test, o modelo vê o exame no treino → métricas infladas.

### 3. Classes a Usar
Artigos focam em **HE (classe 1)** e **EX (classe 2)** apenas.

Seu dataset tem 4 classes:
- 0: MA (Microaneurysms) - 5.897 anotações
- 1: **HE** (Hemorrhages) - **5.165 anotações** ← usar
- 2: **EX** (Hard Exudates) - **13.787 anotações** ← usar
- 3: SE (Soft Exudates) - 820 anotações

**Filtrar para HE/EX apenas!**

## 🚀 Como Usar os Scripts

### 1. Análise Completa
```bash
cd /home/lucas/mestrado/topicos_avancados
python3 dataset_analysis_report.py
```

Isso gera:
- Relatório completo no terminal
- `dataset_stats.json` com estatísticas

### 2. Preparar Dados para U-Net
```bash
python3 prepare_unet_data.py
```

Isso:
- Faz split correto por exame (70/15/15)
- Salva splits em `splits/train.txt`, `splits/val.txt`, `splits/test.txt`
- Gera visualizações de amostras em `visualizations/`
- Salva estatísticas em `prep_stats.json`

### 3. Visualizar Amostras
```python
from prepare_unet_data import FGADRDataPrep

prep = FGADRDataPrep("train/images", "train/labels", target_classes=[1, 2])
prep.visualize_sample("1_1.jpg", target_size=(512, 512))
```

## 📋 Recomendações de Arquitetura

### U-Net Multicanal (Recomendado)
```
Entrada: RGB image (512×512×3)
Saída:   2 canais (512×512×2)
         - Canal 0: HE (Hemorrhages)
         - Canal 1: EX (Hard Exudates)
```

### Loss Function
```python
loss = DiceLoss() + BinaryCrossEntropy()
# Ou Focal Loss se desbalanceamento severo
```

### Data Augmentation
- Horizontal/Vertical Flip
- Rotação (±15°)
- Shift/Scale
- CLAHE (melhora contraste em retina)
- Brilho/Contraste

### Métricas
- **Dice Score** por classe (HE, EX)
- **IoU** (Intersection over Union)
- Precision/Recall por pixel
- Análise qualitativa (visualização)

## 📊 Split Sugerido

Com 327 exames (filtrados para HE/EX):
- **Train:** ~229 exames (~1.370 patches) - 70%
- **Val:** ~49 exames (~295 patches) - 15%
- **Test:** ~49 exames (~295 patches) - 15%

## 🔧 Preparação de Máscaras

Conversão: **Polígonos YOLO → Máscaras Rasterizadas**

```python
# Usar a função do prepare_unet_data.py
mask = prep.yolo_to_mask(
    label_path="train/labels/1_1.txt",
    img_shape=(640, 640),
    target_size=(512, 512)  # redimensionar
)

# mask.shape = (512, 512, 2)
# mask[:,:,0] = HE (0 ou 1)
# mask[:,:,1] = EX (0 ou 1)
```

## 📝 Justificativa Metodológica

Quando escrever seu relatório/artigo:

> "Utilizamos o dataset FGADR (versão pública Kaggle) com 2.289 patches 
> de 383 exames. Filtramos para as classes HE (Hemorrhages) e EX (Hard 
> Exudates), resultando em **1.705 patches de 327 exames**. O split foi 
> realizado **no nível de exame** (não patch) para evitar data leakage, 
> com proporção 70/15/15 para train/val/test."

## ⚡ Quick Start

```bash
# 1. Rodar análise
python3 dataset_analysis_report.py

# 2. Preparar dados
python3 prepare_unet_data.py

# 3. Verificar splits gerados
ls splits/
# train.txt  val.txt  test.txt

# 4. Ver visualizações
ls visualizations/
# sample_train_1.png ... sample_train_5.png

# 5. Ler estatísticas
cat dataset_stats.json
```

## 🆘 Se Algo der Errado

### "Números não batem com o artigo"
✓ Normal! Versões diferentes do dataset.  
✓ Declare explicitamente que usou versão Kaggle.  
✓ Reporte seus números: 1.705 patches, 327 exames.

### "Como justificar a diferença?"
```
"Diferenças podem ser atribuídas à versão pública do dataset 
(Kaggle) vs. versão privada usada em [ARTIGO], além de critérios 
específicos de filtragem de classes."
```

### "Meu modelo não treina bem"
1. Visualize máscaras (podem estar erradas)
2. Verifique se loss diminui
3. Tente Dice Loss pura
4. Reduza complexidade do modelo
5. Aumente augmentation

## 📚 Próximos Passos

1. ✅ Análise do dataset - **CONCLUÍDO**
2. ✅ Sanity checks - **CONCLUÍDO**
3. ✅ Comparação com artigo - **CONCLUÍDO**
4. ⏭️ Implementar PyTorch Dataset
5. ⏭️ Definir arquitetura U-Net
6. ⏭️ Loop de treino
7. ⏭️ Avaliação e visualização

## 📞 Recursos

- **Análise completa:** `ANALISE_REPLICACAO.md`
- **Scripts:** `dataset_analysis_report.py`, `prepare_unet_data.py`
- **Estatísticas:** `dataset_stats.json` (após rodar script)

---

**Status:** ✅ Análise completa e pronta para implementação U-Net

**Data:** 27/12/2025  
**Agente:** FGADR-U-Net Analyst
