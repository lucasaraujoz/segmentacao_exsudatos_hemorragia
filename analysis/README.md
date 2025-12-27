# 📊 Análise de Dados

Resultados das análises do dataset FGADR.

## Arquivos

### Estatísticas JSON
- **dataset_stats.json** - Estatísticas completas do dataset
  - Total de patches e exames
  - Distribuição por classe
  - Patches com HE/EX
  
- **prep_stats.json** - Estatísticas dos splits
  - Train/val/test por exame
  - Distribuição de patches
  - Verificação de leakage

### Listas de Patches
- **best_patches_for_viz.txt** - Top 20 patches com mais lesões
  - Ranking por % de pixels com lesões
  - Útil para visualizações e debugging

## Gerado por

- `utils/dataset_analysis_report.py`
- `utils/prepare_unet_data.py`

## Visualização

```bash
# Ver estatísticas
cat analysis/dataset_stats.json | python -m json.tool

# Top patches
head analysis/best_patches_for_viz.txt
```
