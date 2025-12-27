# 📑 ÍNDICE DO PROJETO

Organização completa do projeto U-Net FGADR.

## 📂 ESTRUTURA ORGANIZADA

```
topicos_avancados/
│
├── 📘 DOCUMENTAÇÃO PRINCIPAL
│   ├── README.md                    ← Início rápido (este arquivo na raiz)
│   └── README_UNET.md               ← Guia completo e detalhado
│
├── 🧠 CÓDIGO PRINCIPAL (4 arquivos essenciais)
│   ├── dataset.py                   ← Dataset PyTorch + augmentations
│   ├── model.py                     ← U-Net + loss functions
│   ├── train.py                     ← Loop de treinamento
│   └── evaluate.py                  ← Avaliação no teste
│
├── ⚙️ SETUP
│   ├── requirements.txt             ← Dependências pip
│   ├── quick_start.sh               ← Script automatizado
│   └── .gitignore                   ← Git ignore rules
│
├── 📊 DADOS
│   ├── train/
│   │   ├── images/                  ← 2,289 patches (512×512)
│   │   └── labels/                  ← Anotações YOLO-seg
│   └── splits/
│       ├── train.txt                ← 1,465 patches
│       ├── val.txt                  ← 309 patches
│       └── test.txt                 ← 355 patches
│
├── 📁 PASTAS ORGANIZADAS
│   ├── docs/                        ← 📚 Toda documentação
│   │   ├── README.md
│   │   ├── COMANDOS_UTEIS.md        ← Cheatsheet
│   │   ├── EXPERIMENTOS.md          ← Templates
│   │   ├── RESUMO_PIPELINE.md       ← Visão geral
│   │   ├── ANALISE_REPLICACAO.md
│   │   ├── DIAGNOSTICO_VISUALIZACOES.md
│   │   ├── INDEX_ANALISE.md
│   │   ├── README_ANALISE.md
│   │   └── RESULTADO_PREPARACAO.md
│   │
│   ├── utils/                       ← 🔧 Scripts auxiliares
│   │   ├── README.md
│   │   ├── dataset_analysis_report.py
│   │   ├── prepare_unet_data.py
│   │   └── data.py
│   │
│   ├── analysis/                    ← 📊 Resultados de análise
│   │   ├── README.md
│   │   ├── dataset_stats.json
│   │   ├── prep_stats.json
│   │   └── best_patches_for_viz.txt
│   │
│   ├── outputs/                     ← 🎨 Visualizações geradas
│   │   ├── README.md
│   │   ├── visualizations/
│   │   └── visualizations_best/
│   │
│   └── archive/                     ← 📁 Referências antigas
│       ├── README.md
│       ├── exudates_hemorragia.pdf
│       ├── yaml_fagdr_5.zip
│       └── data_analise.ipynb
│
└── 🎯 RESULTADOS (gerados após treino)
    ├── checkpoints/                 ← Modelos (.pth)
    ├── runs/                        ← Logs TensorBoard
    ├── configs/                     ← Configs experimentos
    └── evaluation_results/          ← Métricas finais
```

---

## 🎯 NAVEGAÇÃO RÁPIDA

### Começar Agora
```bash
./quick_start.sh              # Setup + treino automatizado
```

### Arquivos Mais Importantes
1. **README.md** (raiz) - Visão geral e quick start
2. **README_UNET.md** - Guia detalhado completo
3. **docs/COMANDOS_UTEIS.md** - Todos os comandos
4. **docs/EXPERIMENTOS.md** - Como documentar resultados

### Scripts Principais
- **dataset.py** - Testar carregamento de dados
- **train.py** - Iniciar treinamento
- **evaluate.py** - Avaliar modelo treinado

### Análise de Dados
- **utils/dataset_analysis_report.py** - Análise completa
- **analysis/dataset_stats.json** - Estatísticas em JSON

---

## 🔍 ENCONTRAR INFORMAÇÕES

| Preciso de... | Onde encontrar |
|---------------|----------------|
| **Começar rápido** | README.md (raiz) |
| **Guia detalhado** | README_UNET.md |
| **Comandos úteis** | docs/COMANDOS_UTEIS.md |
| **Troubleshooting** | README_UNET.md seção "Troubleshooting" |
| **Documentar experimento** | docs/EXPERIMENTOS.md |
| **Estatísticas dataset** | analysis/dataset_stats.json |
| **Visualizações** | outputs/visualizations_best/ |
| **Artigo referência** | archive/exudates_hemorragia.pdf |

---

## 📊 FLUXO DE TRABALHO

```
1. Setup
   └─→ ./quick_start.sh

2. Análise (opcional)
   ├─→ python utils/dataset_analysis_report.py
   └─→ python utils/prepare_unet_data.py

3. Verificar dados
   └─→ python dataset.py

4. Treinar
   ├─→ python train.py
   └─→ tensorboard --logdir runs

5. Avaliar
   ├─→ Editar checkpoint_path em evaluate.py
   └─→ python evaluate.py

6. Documentar
   └─→ Preencher docs/EXPERIMENTOS.md
```

---

## 🧹 LIMPEZA

A organização atual mantém:
- **Raiz:** Apenas arquivos essenciais (4 scripts + 2 READMEs + config)
- **docs/:** Toda documentação
- **utils/:** Scripts auxiliares
- **analysis/:** Dados de análise
- **outputs/:** Visualizações
- **archive/:** Materiais de referência

**Antes:** 40+ arquivos espalhados  
**Depois:** 10 arquivos na raiz + pastas organizadas

---

## 💡 DICAS

1. **Sempre começar com README.md** (raiz) para visão geral
2. **docs/COMANDOS_UTEIS.md** é seu cheatsheet
3. **Cada pasta tem seu README.md** explicando o conteúdo
4. **archive/** contém material antigo mas útil para referência
5. **.gitignore** já configurado para não commitar outputs pesados

---

**Última atualização:** 27/12/2024  
**Status:** ✅ Projeto organizado e pronto para uso
