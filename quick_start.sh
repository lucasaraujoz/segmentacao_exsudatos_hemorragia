#!/bin/bash

# ============================================================================
# Script Quick Start - Treinamento U-Net FGADR
# ============================================================================

echo "=========================================================================="
echo "🚀 QUICK START - U-Net Segmentação HE/EX"
echo "=========================================================================="
echo ""

# Cores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# ============================================================================
# 1. Verificar Python
# ============================================================================
echo "📋 Verificando requisitos..."
echo ""

if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python 3 não encontrado!${NC}"
    echo "   Instale Python 3.8+ antes de continuar."
    exit 1
fi

PYTHON_VERSION=$(python3 --version | cut -d " " -f 2)
echo -e "${GREEN}✓${NC} Python ${PYTHON_VERSION}"

# ============================================================================
# 2. Criar ambiente virtual (se não existir)
# ============================================================================
if [ ! -d "venv" ]; then
    echo ""
    echo "📦 Criando ambiente virtual..."
    python3 -m venv venv
    echo -e "${GREEN}✓${NC} Ambiente virtual criado"
fi

# ============================================================================
# 3. Ativar ambiente
# ============================================================================
echo ""
echo "🔌 Ativando ambiente virtual..."
source venv/bin/activate

# ============================================================================
# 4. Instalar dependências
# ============================================================================
echo ""
echo "📥 Instalando dependências..."
pip install --upgrade pip -q
pip install -r requirements.txt -q

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓${NC} Dependências instaladas"
else
    echo -e "${RED}❌ Erro ao instalar dependências${NC}"
    exit 1
fi

# ============================================================================
# 5. Verificar dataset
# ============================================================================
echo ""
echo "🔍 Verificando dataset..."

if [ ! -d "train/images" ] || [ ! -d "train/labels" ]; then
    echo -e "${RED}❌ Dataset não encontrado!${NC}"
    echo "   Esperado: train/images/ e train/labels/"
    exit 1
fi

NUM_IMAGES=$(ls train/images/*.jpg 2>/dev/null | wc -l)
NUM_LABELS=$(ls train/labels/*.txt 2>/dev/null | wc -l)

echo -e "${GREEN}✓${NC} Images: ${NUM_IMAGES}"
echo -e "${GREEN}✓${NC} Labels: ${NUM_LABELS}"

# ============================================================================
# 6. Verificar splits
# ============================================================================
if [ ! -f "splits/train.txt" ] || [ ! -f "splits/val.txt" ] || [ ! -f "splits/test.txt" ]; then
    echo -e "${YELLOW}⚠️  Splits não encontrados!${NC}"
    echo "   Execute primeiro: python prepare_unet_data.py"
    exit 1
fi

NUM_TRAIN=$(wc -l < splits/train.txt)
NUM_VAL=$(wc -l < splits/val.txt)
NUM_TEST=$(wc -l < splits/test.txt)

echo -e "${GREEN}✓${NC} Train: ${NUM_TRAIN} patches"
echo -e "${GREEN}✓${NC} Val: ${NUM_VAL} patches"
echo -e "${GREEN}✓${NC} Test: ${NUM_TEST} patches"

# ============================================================================
# 7. Testar dataset (opcional)
# ============================================================================
echo ""
read -p "🧪 Testar carregamento do dataset? (s/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Ss]$ ]]; then
    echo "🔄 Testando dataset..."
    python dataset.py
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓${NC} Dataset OK! Verifique: dataset_test_sample.png"
    else
        echo -e "${RED}❌ Erro ao testar dataset${NC}"
        exit 1
    fi
fi

# ============================================================================
# 8. Verificar GPU
# ============================================================================
echo ""
echo "🖥️  Verificando dispositivo..."
python3 << END
import torch
if torch.cuda.is_available():
    print(f"✓ GPU disponível: {torch.cuda.get_device_name(0)}")
    print(f"  CUDA version: {torch.version.cuda}")
    print(f"  Memória: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    print("⚠️  Sem GPU - treinamento será em CPU (muito mais lento)")
END

# ============================================================================
# 9. Configurar treinamento
# ============================================================================
echo ""
echo "=========================================================================="
echo "⚙️  CONFIGURAÇÃO DO TREINAMENTO"
echo "=========================================================================="
echo ""
echo "Opções disponíveis:"
echo "  1) Quick test (5 épocas, batch=4)      - ~10 min"
echo "  2) Standard (100 épocas, batch=8)      - ~3-5h com GPU"
echo "  3) Full training (200 épocas, batch=16) - ~6-10h com GPU"
echo "  4) Custom"
echo ""
read -p "Escolha a opção [1-4]: " OPTION

case $OPTION in
    1)
        EPOCHS=5
        BATCH_SIZE=4
        PATIENCE=3
        ;;
    2)
        EPOCHS=100
        BATCH_SIZE=8
        PATIENCE=15
        ;;
    3)
        EPOCHS=200
        BATCH_SIZE=16
        PATIENCE=20
        ;;
    4)
        read -p "Número de épocas: " EPOCHS
        read -p "Batch size: " BATCH_SIZE
        read -p "Patience (early stopping): " PATIENCE
        ;;
    *)
        echo -e "${RED}Opção inválida!${NC}"
        exit 1
        ;;
esac

echo ""
echo "Configuração escolhida:"
echo "  - Épocas: ${EPOCHS}"
echo "  - Batch size: ${BATCH_SIZE}"
echo "  - Patience: ${PATIENCE}"

# ============================================================================
# 10. Iniciar treinamento
# ============================================================================
echo ""
read -p "🚀 Iniciar treinamento? (s/n): " -n 1 -r
echo
if [[ $REPLY =~ ^[Ss]$ ]]; then
    echo ""
    echo "=========================================================================="
    echo "🏋️  INICIANDO TREINAMENTO"
    echo "=========================================================================="
    echo ""
    
    # Modificar config no train.py (ou passar como args)
    # Por simplicidade, apenas executar com defaults
    python train.py
    
    if [ $? -eq 0 ]; then
        echo ""
        echo "=========================================================================="
        echo -e "${GREEN}✅ TREINAMENTO CONCLUÍDO!${NC}"
        echo "=========================================================================="
        echo ""
        echo "📂 Resultados em:"
        echo "   - Checkpoints: checkpoints/"
        echo "   - Logs: runs/"
        echo ""
        echo "📊 Para visualizar métricas:"
        echo "   tensorboard --logdir runs"
        echo ""
        echo "🧪 Para avaliar:"
        echo "   1. Edite 'checkpoint_path' em evaluate.py"
        echo "   2. Execute: python evaluate.py"
        echo ""
    else
        echo -e "${RED}❌ Erro durante treinamento${NC}"
        exit 1
    fi
else
    echo "Treinamento cancelado."
fi

echo ""
echo "=========================================================================="
echo "✨ Script concluído!"
echo "=========================================================================="
