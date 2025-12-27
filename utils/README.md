# 🔧 Utilitários

Scripts auxiliares para análise e preparação dos dados.

## Arquivos

### Análise do Dataset
- **dataset_analysis_report.py** - Análise completa do FGADR
  - Conta patches, exames, classes
  - Sanity checks (image-label consistency)
  - Gera `dataset_stats.json`
  
### Preparação dos Dados
- **prepare_unet_data.py** - Preparação para treinamento
  - Conversão YOLO → máscaras pixel-wise
  - Split por exame (train/val/test)
  - Geração de visualizações
  - Gera `prep_stats.json`

### Outros
- **data.py** - Scripts antigos de manipulação de dados

## Uso

```bash
# Análise completa
python utils/dataset_analysis_report.py

# Preparação + visualizações
python utils/prepare_unet_data.py
```

## Outputs

- `analysis/dataset_stats.json` - Estatísticas completas
- `analysis/prep_stats.json` - Estatísticas dos splits
- `analysis/best_patches_for_viz.txt` - Top patches por lesão
- `outputs/visualizations/` - Imagens geradas
