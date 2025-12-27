#!/usr/bin/env python3
"""
🚀 Script Completo de Experimento
Treina → Valida → Testa → Salva Resultados

Uso:
    python run_experiment.py --epochs 100 --encoder resnet50
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

import torch

# Importa os módulos do projeto
from train import setup_training, get_config
from evaluate import evaluate_from_config


def parse_args():
    """Parse argumentos da linha de comando"""
    parser = argparse.ArgumentParser(description='Executa experimento completo de segmentação')
    
    # Dataset
    parser.add_argument('--data-dir', type=str, default='train',
                        help='Diretório do dataset')
    parser.add_argument('--batch-size', type=int, default=8,
                        help='Batch size')
    
    # Modelo
    parser.add_argument('--encoder', type=str, default='resnet34',
                        choices=['resnet34', 'resnet50', 'efficientnet-b3', 'efficientnet-b4'],
                        help='Encoder da U-Net')
    parser.add_argument('--weights', type=str, default='imagenet',
                        help='Pesos pré-treinados')
    
    # Treinamento
    parser.add_argument('--epochs', type=int, default=100,
                        help='Número de épocas')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience')
    
    # Loss
    parser.add_argument('--loss', type=str, default='dicebce',
                        choices=['dice', 'dicebce', 'focal'],
                        help='Loss function')
    parser.add_argument('--dice-weight', type=float, default=0.7,
                        help='Peso do Dice na DiceBCE loss')
    
    # Outros
    parser.add_argument('--experiment-name', type=str, default=None,
                        help='Nome do experimento (auto-gerado se não fornecido)')
    parser.add_argument('--skip-train', action='store_true',
                        help='Pula treino (apenas avalia modelo existente)')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Checkpoint para avaliar (quando --skip-train)')
    
    return parser.parse_args()


def run_training(config: dict) -> Path:
    """
    Executa treinamento
    
    Returns:
        Path para o melhor checkpoint
    """
    print("\n" + "=" * 80)
    print("🎯 FASE 1: TREINAMENTO + VALIDAÇÃO")
    print("=" * 80 + "\n")
    
    # Cria trainer
    trainer = setup_training(config)
    
    # Treina
    trainer.train(
        num_epochs=config['num_epochs'],
        patience=config['patience']
    )
    
    # Retorna path do melhor modelo
    best_model = trainer.checkpoint_dir / 'best_model.pth'
    
    print(f"\n✅ Treino concluído! Melhor modelo: {best_model}")
    print(f"   Val Dice: {trainer.best_val_dice:.4f}\n")
    
    return best_model


def run_evaluation(checkpoint_path: Path, config: dict) -> dict:
    """
    Executa avaliação no conjunto de teste
    
    Returns:
        Dicionário com resultados
    """
    print("\n" + "=" * 80)
    print("🎯 FASE 2: AVALIAÇÃO NO CONJUNTO DE TESTE")
    print("=" * 80 + "\n")
    
    # Configuração para avaliação
    eval_config = {
        'checkpoint_path': str(checkpoint_path),
        'data_dir': config['data_dir'],
        'batch_size': config['batch_size'],
        'num_visualizations': 20,
        'output_dir': 'evaluation_results'
    }
    
    # Avalia
    results = evaluate_from_config(eval_config)
    
    print("\n✅ Avaliação concluída!")
    
    return results


def save_experiment_report(config: dict, checkpoint_path: Path, test_results: dict, output_dir: Path):
    """Salva relatório completo do experimento"""
    
    # Carrega checkpoint para pegar métricas de validação
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    report = {
        'experiment_name': config['experiment_name'],
        'timestamp': datetime.now().isoformat(),
        
        # Configuração
        'config': {
            'encoder': config['encoder_name'],
            'encoder_weights': config['encoder_weights'],
            'num_epochs': config['num_epochs'],
            'batch_size': config['batch_size'],
            'learning_rate': config['learning_rate'],
            'loss_function': config['loss_name'],
            'dice_weight': config.get('dice_weight', 0.5),
            'patience': config['patience'],
        },
        
        # Dataset
        'dataset': {
            'train_size': len(config.get('train_dataset', [])),
            'val_size': len(config.get('val_dataset', [])),
            'test_size': test_results['num_samples'],
        },
        
        # Resultados de Validação
        'validation': {
            'best_epoch': checkpoint['epoch'],
            'best_val_dice': checkpoint['best_val_dice'],
        },
        
        # Resultados de Teste (métricas estão no nível superior de test_results)
        'test': {
            'dice_he': test_results['dice_he'],
            'dice_ex': test_results['dice_ex'],
            'dice_mean': test_results['dice_mean'],
            'iou_he': test_results['iou_he'],
            'iou_ex': test_results['iou_ex'],
        },
        
        # Arquivos
        'files': {
            'checkpoint': str(checkpoint_path),
            'config': str(output_dir / 'configs' / f"{config['experiment_name']}.json"),
            'tensorboard': str(output_dir / 'runs' / config['experiment_name']),
        }
    }
    
    # Salva JSON
    report_path = output_dir / 'experiments' / f"{config['experiment_name']}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    # Salva Markdown
    md_path = output_dir / 'experiments' / f"{config['experiment_name']}.md"
    
    with open(md_path, 'w') as f:
        f.write(f"# Experimento: {config['experiment_name']}\n\n")
        f.write(f"**Data:** {datetime.now().strftime('%d/%m/%Y %H:%M')}\n\n")
        
        f.write("## ⚙️ Configuração\n\n")
        f.write(f"- **Encoder:** {config['encoder_name']}\n")
        f.write(f"- **Épocas:** {config['num_epochs']}\n")
        f.write(f"- **Batch Size:** {config['batch_size']}\n")
        f.write(f"- **Learning Rate:** {config['learning_rate']}\n")
        f.write(f"- **Loss:** {config['loss_name']}\n")
        if config['loss_name'] == 'dicebce':
            f.write(f"- **Dice Weight:** {config.get('dice_weight', 0.5)}\n")
        f.write(f"- **Patience:** {config['patience']}\n\n")
        
        f.write("## 📊 Resultados\n\n")
        f.write("### Validação (Melhor Época)\n\n")
        f.write(f"- **Época:** {checkpoint['epoch']}\n")
        f.write(f"- **Dice Mean:** {checkpoint['best_val_dice']:.4f}\n\n")
        
        f.write("### Teste\n\n")
        metrics = test_results  # metrics estão no nível superior
        f.write(f"- **Dice HE:** {metrics['dice_he']['mean']:.4f} ± {metrics['dice_he']['std']:.4f}\n")
        f.write(f"- **Dice EX:** {metrics['dice_ex']['mean']:.4f} ± {metrics['dice_ex']['std']:.4f}\n")
        f.write(f"- **Dice Mean:** {metrics['dice_mean']['mean']:.4f}\n")
        f.write(f"- **IoU HE:** {metrics['iou_he']['mean']:.4f} ± {metrics['iou_he']['std']:.4f}\n")
        f.write(f"- **IoU EX:** {metrics['iou_ex']['mean']:.4f} ± {metrics['iou_ex']['std']:.4f}\n\n")
        
        f.write("## 📁 Arquivos\n\n")
        f.write(f"- Checkpoint: `{checkpoint_path}`\n")
        f.write(f"- TensorBoard: `{report['files']['tensorboard']}`\n")
        f.write(f"- Visualizações: `evaluation_results/visualizations/`\n")
    
    print(f"\n📄 Relatório salvo:")
    print(f"   JSON: {report_path}")
    print(f"   MD:   {md_path}")
    
    return report_path


def main():
    """Função principal"""
    args = parse_args()
    
    # Banner
    print("\n" + "=" * 80)
    print("🚀 EXPERIMENTO COMPLETO - FGADR SEGMENTATION")
    print("=" * 80)
    
    # Configuração
    config = get_config()
    
    # Atualiza config com argumentos
    config.update({
        'data_dir': args.data_dir,
        'batch_size': args.batch_size,
        'encoder_name': args.encoder,
        'encoder_weights': args.weights,
        'num_epochs': args.epochs,
        'learning_rate': args.lr,
        'patience': args.patience,
        'loss_name': args.loss,
        'dice_weight': args.dice_weight,
    })
    
    # Nome do experimento
    if args.experiment_name:
        config['experiment_name'] = args.experiment_name
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        config['experiment_name'] = f"unet_{args.encoder}_{timestamp}"
    
    print(f"\n📌 Experimento: {config['experiment_name']}")
    print(f"   Encoder: {args.encoder}")
    print(f"   Épocas: {args.epochs}")
    print(f"   Loss: {args.loss} (dice_weight={args.dice_weight})")
    
    # Fase 1: Treinamento
    if not args.skip_train:
        checkpoint_path = run_training(config)
    else:
        if not args.checkpoint:
            print("❌ Erro: --checkpoint necessário quando --skip-train")
            sys.exit(1)
        checkpoint_path = Path(args.checkpoint)
        if not checkpoint_path.exists():
            print(f"❌ Erro: Checkpoint não encontrado: {checkpoint_path}")
            sys.exit(1)
        print(f"\n⏭️  Pulando treino, usando checkpoint: {checkpoint_path}")
    
    # Fase 2: Avaliação
    test_results = run_evaluation(checkpoint_path, config)
    
    # Fase 3: Relatório
    print("\n" + "=" * 80)
    print("🎯 FASE 3: GERANDO RELATÓRIO")
    print("=" * 80 + "\n")
    
    output_dir = Path('.')
    report_path = save_experiment_report(config, checkpoint_path, test_results, output_dir)
    
    # Resumo Final
    print("\n" + "=" * 80)
    print("✅ EXPERIMENTO CONCLUÍDO COM SUCESSO!")
    print("=" * 80)
    print(f"\n📊 Resultados:")
    print(f"   Val Dice:  {test_results.get('val_dice', 'N/A')}")
    print(f"   Test Dice: {test_results['dice_mean']['mean']:.4f} (HE: {test_results['dice_he']['mean']:.4f}, EX: {test_results['dice_ex']['mean']:.4f})")
    print(f"\n📁 Arquivos:")
    print(f"   Checkpoint: checkpoints/{config['experiment_name']}/best_model.pth")
    print(f"   Relatório:  {report_path}")
    print(f"   Logs:       runs/{config['experiment_name']}/")
    print("\n" + "=" * 80 + "\n")


if __name__ == '__main__':
    main()
