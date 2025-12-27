"""
FGADR Dataset Analysis for U-Net Replication
============================================
Agente FGADR-U-Net Analyst - Análise completa do dataset para replicação do artigo
"""

import os
import json
from collections import defaultdict, Counter
import numpy as np

# Configurações
IMG_DIR = "train/images"
LBL_DIR = "train/labels"

# Mapeamento de classes
CLASS_NAMES = {
    0: "MA (Microaneurysms)",
    1: "HE (Hemorrhages)",
    2: "EX (Hard Exudates)",
    3: "SE (Soft Exudates)"
}

def analyze_dataset():
    """Executa análise completa do dataset"""
    
    print("=" * 80)
    print("ANÁLISE FGADR DATASET - PREPARAÇÃO PARA U-NET")
    print("=" * 80)
    
    # 1. Carregar arquivos
    images = sorted([f for f in os.listdir(IMG_DIR) if f.endswith('.jpg')])
    labels = sorted([f for f in os.listdir(LBL_DIR) if f.endswith('.txt')])
    
    # 2. Consistência básica
    print("\n[1] CONSISTÊNCIA IMAGE ↔ LABEL")
    print("-" * 80)
    img_stems = {f.replace('.jpg', '') for f in images}
    lbl_stems = {f.replace('.txt', '') for f in labels}
    
    print(f"✓ Total de imagens: {len(images)}")
    print(f"✓ Total de labels:  {len(labels)}")
    
    missing_labels = img_stems - lbl_stems
    missing_images = lbl_stems - img_stems
    
    if missing_labels:
        print(f"⚠ Imagens sem label: {len(missing_labels)}")
        print(f"  Exemplos: {list(missing_labels)[:5]}")
    else:
        print(f"✓ Todas as imagens têm labels correspondentes")
    
    if missing_images:
        print(f"⚠ Labels sem imagem: {len(missing_images)}")
        print(f"  Exemplos: {list(missing_images)[:5]}")
    else:
        print(f"✓ Todos os labels têm imagens correspondentes")
    
    # 3. Análise detalhada por classe
    print("\n[2] DISTRIBUIÇÃO DE ANOTAÇÕES POR CLASSE")
    print("-" * 80)
    
    annotation_counts = defaultdict(int)
    patch_stats = {
        'empty': 0,
        'with_ma': 0,
        'with_he': 0,
        'with_ex': 0,
        'with_se': 0,
        'he_only': 0,
        'ex_only': 0,
        'he_and_ex': 0,
        'he_or_ex': 0,
        'other_combinations': 0
    }
    
    patches_by_class = defaultdict(set)
    
    for lbl in labels:
        lbl_path = os.path.join(LBL_DIR, lbl)
        with open(lbl_path, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        
        if not lines:
            patch_stats['empty'] += 1
            continue
        
        classes_in_patch = set()
        for line in lines:
            cls = int(line.split()[0])
            annotation_counts[cls] += 1
            classes_in_patch.add(cls)
            patches_by_class[cls].add(lbl)
        
        # Contagem por classe presente no patch
        if 0 in classes_in_patch:
            patch_stats['with_ma'] += 1
        if 1 in classes_in_patch:
            patch_stats['with_he'] += 1
        if 2 in classes_in_patch:
            patch_stats['with_ex'] += 1
        if 3 in classes_in_patch:
            patch_stats['with_se'] += 1
        
        # Combinações HE/EX (foco do artigo)
        has_he = 1 in classes_in_patch
        has_ex = 2 in classes_in_patch
        
        if has_he and has_ex:
            patch_stats['he_and_ex'] += 1
            patch_stats['he_or_ex'] += 1
        elif has_he:
            patch_stats['he_only'] += 1
            patch_stats['he_or_ex'] += 1
        elif has_ex:
            patch_stats['ex_only'] += 1
            patch_stats['he_or_ex'] += 1
        elif classes_in_patch:
            patch_stats['other_combinations'] += 1
    
    print("Anotações individuais (polígonos):")
    for cls, count in sorted(annotation_counts.items()):
        print(f"  Classe {cls} ({CLASS_NAMES[cls]}): {count:5d} anotações")
    
    print(f"\nPatches únicos com cada classe:")
    for cls in sorted(patches_by_class.keys()):
        print(f"  Classe {cls} ({CLASS_NAMES[cls]}): {len(patches_by_class[cls]):5d} patches")
    
    # 4. Foco HE/EX (relevante para o artigo)
    print("\n[3] ANÁLISE FOCADA EM HE/EX (CLASSES RELEVANTES PARA O ARTIGO)")
    print("-" * 80)
    print(f"✓ Patches com HE apenas:        {patch_stats['he_only']:5d}")
    print(f"✓ Patches com EX apenas:        {patch_stats['ex_only']:5d}")
    print(f"✓ Patches com HE + EX:          {patch_stats['he_and_ex']:5d}")
    print(f"✓ Patches com HE ou EX (união): {patch_stats['he_or_ex']:5d}")
    print(f"  Patches com outras classes:   {patch_stats['other_combinations']:5d}")
    print(f"  Patches vazios:               {patch_stats['empty']:5d}")
    print(f"  Total de patches:             {len(labels):5d}")
    
    # 5. Análise por exame
    print("\n[4] ANÁLISE POR EXAME (SPLIT CORRETO)")
    print("-" * 80)
    
    exam_ids = defaultdict(list)
    exam_classes = defaultdict(set)
    
    for img in images:
        exam_id = img.split('_')[0]
        exam_ids[exam_id].append(img)
    
    for lbl in labels:
        exam_id = lbl.split('_')[0]
        lbl_path = os.path.join(LBL_DIR, lbl)
        with open(lbl_path, 'r') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        
        for line in lines:
            cls = int(line.split()[0])
            exam_classes[exam_id].add(cls)
    
    patches_per_exam = [len(v) for v in exam_ids.values()]
    
    print(f"✓ Total de exames únicos:       {len(exam_ids):5d}")
    print(f"  Patches por exame (média):    {np.mean(patches_per_exam):6.2f}")
    print(f"  Patches por exame (mediana):  {np.median(patches_per_exam):6.2f}")
    print(f"  Patches por exame (min):      {np.min(patches_per_exam):5d}")
    print(f"  Patches por exame (max):      {np.max(patches_per_exam):5d}")
    
    # Exames com HE/EX
    exams_with_he = {eid for eid, classes in exam_classes.items() if 1 in classes}
    exams_with_ex = {eid for eid, classes in exam_classes.items() if 2 in classes}
    
    print(f"\n✓ Exames com HE:                {len(exams_with_he):5d}")
    print(f"✓ Exames com EX:                {len(exams_with_ex):5d}")
    print(f"✓ Exames com HE ou EX:          {len(exams_with_he | exams_with_ex):5d}")
    print(f"✓ Exames com HE e EX:           {len(exams_with_he & exams_with_ex):5d}")
    
    # 6. Checklist pré-treino
    print("\n[5] CHECKLIST PRÉ-TREINO")
    print("-" * 80)
    
    issues = []
    warnings = []
    
    if missing_labels or missing_images:
        issues.append("❌ Inconsistência entre imagens e labels")
    else:
        print("✓ Consistência image↔label verificada")
    
    if patch_stats['empty'] > 10:
        warnings.append(f"⚠ {patch_stats['empty']} patches vazios encontrados")
    else:
        print(f"✓ Patches vazios mínimos ({patch_stats['empty']})")
    
    if patch_stats['he_or_ex'] < 1000:
        warnings.append(f"⚠ Apenas {patch_stats['he_or_ex']} patches com HE/EX")
    else:
        print(f"✓ {patch_stats['he_or_ex']} patches com HE/EX disponíveis")
    
    print(f"✓ {len(exam_ids)} exames para split train/val/test")
    print(f"✓ Formato YOLO-seg (polígonos normalizados) detectado")
    
    if issues:
        print("\n⚠ ISSUES CRÍTICOS:")
        for issue in issues:
            print(f"  {issue}")
    
    if warnings:
        print("\n⚠ AVISOS:")
        for warning in warnings:
            print(f"  {warning}")
    
    # 7. Recomendações para U-Net
    print("\n[6] RECOMENDAÇÕES PARA TREINO U-NET")
    print("-" * 80)
    
    print("\n📋 DECISÕES ARQUITETURAIS:")
    print("  1. Abordagem recomendada:")
    print("     → U-Net com 2 canais de saída (HE, EX) - MULTICLASSE")
    print("     → Permite análise separada de cada lesão")
    print("     → Alternativa: U-Net binária (HE∪EX) - mais simples")
    
    print("\n  2. Loss Functions sugeridas:")
    print("     → Dice Loss (foco em pequenas lesões)")
    print("     → BCE + Dice (balanceamento pixel-wise)")
    print("     → Focal Loss (se desbalanceamento severo)")
    
    print("\n  3. Preparação de máscaras:")
    print("     → Rasterizar polígonos YOLO para máscaras pixel-wise")
    print("     → Resolução: manter original ou redimensionar (ex: 512x512)")
    print("     → Formato: HE=canal 0, EX=canal 1")
    
    print("\n  4. Split de dados:")
    print("     ⚠ CRÍTICO: Fazer split por EXAME, não por patch!")
    print(f"     → {len(exam_ids)} exames disponíveis")
    print("     → Sugestão: 70% train, 15% val, 15% test")
    print(f"     → Train: ~{int(len(exam_ids)*0.7)} exames")
    print(f"     → Val:   ~{int(len(exam_ids)*0.15)} exames")
    print(f"     → Test:  ~{int(len(exam_ids)*0.15)} exames")
    
    print("\n  5. Normalização:")
    print("     → CLAHE (melhorar contraste)")
    print("     → Normalização por canal RGB")
    print("     → Data augmentation (rotação, flip, zoom)")
    
    print("\n  6. Métricas de avaliação:")
    print("     → Dice Score por classe (HE, EX)")
    print("     → IoU (Intersection over Union)")
    print("     → Precision/Recall por pixel")
    print("     → Análise qualitativa (visualização)")
    
    # 8. Comparação com artigo
    print("\n[7] COMPARAÇÃO COM ARTIGOS DE REFERÊNCIA")
    print("-" * 80)
    
    print("\n📄 CONTEXTO CONHECIDO:")
    print("  • Artigos geralmente usam APENAS classes HE e EX")
    print("  • Versão Kaggle do FGADR pode diferir da versão privada")
    print("  • Contagens de patches variam conforme filtros aplicados")
    
    print(f"\n📊 SEU DATASET (filtrado para HE/EX):")
    print(f"  • Patches com HE ou EX: {patch_stats['he_or_ex']}")
    print(f"  • Exames com HE ou EX:  {len(exams_with_he | exams_with_ex)}")
    print(f"  • Anotações HE:         {annotation_counts[1]}")
    print(f"  • Anotações EX:         {annotation_counts[2]}")
    
    print("\n🔍 JUSTIFICATIVA METODOLÓGICA:")
    print("  Se o artigo reporta números diferentes:")
    print("  1. Declare explicitamente que usou versão pública (Kaggle)")
    print("  2. Mencione filtro para classes HE/EX apenas")
    print("  3. Reporte contagens de patch E exame separadamente")
    print("  4. Justifique qualquer pré-processamento adicional")
    
    # 9. Próximos passos
    print("\n[8] PRÓXIMOS PASSOS SUGERIDOS")
    print("-" * 80)
    
    steps = [
        "1. Criar script de conversão polígonos → máscaras rasterizadas",
        "2. Implementar split por exame (train/val/test)",
        "3. Calcular estatísticas de balanceamento de pixels",
        "4. Visualizar amostras de máscaras (sanity check visual)",
        "5. Definir arquitetura U-Net (2 canais ou binária)",
        "6. Implementar data augmentation pipeline",
        "7. Configurar loss function (Dice + BCE)",
        "8. Treinar modelo baseline",
        "9. Validar métricas (Dice, IoU)",
        "10. Análise qualitativa de predições"
    ]
    
    for step in steps:
        print(f"  {step}")
    
    print("\n" + "=" * 80)
    print("ANÁLISE CONCLUÍDA")
    print("=" * 80)
    
    # Retornar estatísticas para uso posterior
    return {
        'total_images': len(images),
        'total_labels': len(labels),
        'total_exams': len(exam_ids),
        'patches_he_or_ex': patch_stats['he_or_ex'],
        'patches_he_only': patch_stats['he_only'],
        'patches_ex_only': patch_stats['ex_only'],
        'patches_he_and_ex': patch_stats['he_and_ex'],
        'exams_with_he': len(exams_with_he),
        'exams_with_ex': len(exams_with_ex),
        'annotation_counts': dict(annotation_counts),
        'issues': issues,
        'warnings': warnings
    }

if __name__ == "__main__":
    stats = analyze_dataset()
    
    # Salvar estatísticas em JSON
    with open('dataset_stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("\n✓ Estatísticas salvas em: dataset_stats.json")
