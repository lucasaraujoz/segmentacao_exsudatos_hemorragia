# 🔬 FGADR U-Net Segmentation

Segmentação pixel-wise de Hemorragias (HE) e Exudatos Duros (EX) em imagens de retina usando U-Net.

## � Quick Start

### 1️⃣ Rodar Experimento Completo (Treino + Teste)

```bash
# Experimento básico (ResNet34, 100 épocas)
python run_experiment.py --epochs 100

# Experimento avançado (ResNet50, 150 épocas, DiceBCE com peso 0.7)
python run_experiment.py --encoder resnet50 --epochs 150 --dice-weight 0.7

# Apenas avaliar modelo já treinado
python run_experiment.py --skip-train --checkpoint checkpoints/unet_resnet34_XXXXXX/best_model.pth
```

### 2️⃣ Opções Disponíveis

```bash
python run_experiment.py --help

Principais argumentos:
  --epochs N              Número de épocas (padrão: 100)
  --encoder NAME          resnet34, resnet50, efficientnet-b3 (padrão: resnet34)
  --batch-size N          Batch size (padrão: 8)
  --lr LR                 Learning rate (padrão: 1e-4)
  --dice-weight W         Peso do Dice na loss (padrão: 0.7)
  --patience N            Early stopping patience (padrão: 15)
  --experiment-name NAME  Nome customizado (auto-gerado se omitido)
```

## 📁 Estrutura do Projeto

```
 run_experiment.py        # 🎯 Script principal (tudo-em-um)
 train.py                 # Treinamento standalone
 evaluate.py              # Avaliação standalone
 dataset.py               # Dataset PyTorch
 model.py                 # Arquitetura U-Net

 train/                   # Dataset FGADR
   ├── images/
   └── labels/

 experiments/             # Relatórios de experimentos
   └── RESULTADO_EXPERIMENTO_01.md

 checkpoints/             # Modelos salvos
 runs/                    # TensorBoard logs
 evaluation_results/      # Resultados de teste + visualizações

 docs/                    # Documentação
 utils/                   # Scripts utilitários
 analysis/                # Estatísticas do dataset
```

## 📊 O que o `run_experiment.py` faz?

1. **Treina** o modelo no conjunto de treino
2. **Valida** a cada época e salva o melhor modelo
3. **Testa** o melhor modelo no conjunto de teste
4. **Gera** relatório completo (JSON + Markdown)
5. **Salva** visualizações das predições

**Arquivos gerados:**
- `checkpoints/{experiment_name}/best_model.pth` - Melhor modelo
- `experiments/{experiment_name}.json` - Relatório JSON
- `experiments/{experiment_name}.md` - Relatório Markdown
- `runs/{experiment_name}/` - Logs TensorBoard
- `evaluation_results/visualizations/` - Predições visualizadas

## 🎯 Resultados do Baseline

**Experimento 01** (ResNet34, 10 épocas):
- Val Dice: 0.4774
- Test Dice: 0.4401 (HE: 0.3807, EX: 0.4995)

Ver: `experiments/RESULTADO_EXPERIMENTO_01.md`

## 📚 Documentação

- `docs/RESUMO_PIPELINE.md` - Overview do pipeline
- `docs/EXPERIMENTOS.md` - Template para experimentos
- `docs/COMANDOS_UTEIS.md` - Comandos úteis
- `PROJECT_INDEX.md` - Navegação completa

## 🛠️ Desenvolvimento

### Treinar manualmente
```bash
python train.py
```

### Avaliar manualmente
```bash
python evaluate.py
```

### TensorBoard
```bash
tensorboard --logdir runs/
```

## 📝 Dataset

FGADR (Kaggle) - 2,289 patches (512×512) de 383 exames:
- Train: 1,465 patches (228 exames)
- Val: 309 patches (49 exames)  
- Test: 355 patches (50 exames)

Split por exame para evitar data leakage.

## 🎓 Agente FGADR-U-Net Analyst

Este projeto segue boas práticas para:
- ✅ Split por exame (não por patch)
- ✅ Apenas HE e EX (classes 1 e 2)
- ✅ Sanity checks antes do treino
- ✅ Comparações metodológicas defensáveis

---

**Status:** ✅ Pipeline validado e funcional  
**Última atualização:** 27/12/2024
