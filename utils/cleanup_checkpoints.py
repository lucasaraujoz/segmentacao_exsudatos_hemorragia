#!/usr/bin/env python3
"""
🧹 Script de Limpeza de Checkpoints

Remove checkpoints antigos mantendo apenas o best_model.pth de cada experimento.

Uso:
    python utils/cleanup_checkpoints.py                    # Modo dry-run (apenas mostra o que seria deletado)
    python utils/cleanup_checkpoints.py --confirm          # Realmente deleta
    python utils/cleanup_checkpoints.py --keep-last 3      # Mantém últimos 3 checkpoints
"""

import argparse
from pathlib import Path
import shutil


def format_size(bytes_size):
    """Formata tamanho em bytes para leitura humana"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} TB"


def cleanup_checkpoints(checkpoints_dir='checkpoints', dry_run=True, keep_last=0):
    """
    Remove checkpoints desnecessários
    
    Args:
        checkpoints_dir: Diretório raiz dos checkpoints
        dry_run: Se True, apenas mostra o que seria deletado (não deleta)
        keep_last: Número de checkpoints recentes a manter (além do best_model.pth)
    """
    checkpoints_path = Path(checkpoints_dir)
    
    if not checkpoints_path.exists():
        print(f"❌ Diretório não encontrado: {checkpoints_dir}")
        return
    
    print("\n" + "=" * 80)
    print("🧹 LIMPEZA DE CHECKPOINTS")
    print("=" * 80)
    print(f"Diretório: {checkpoints_path.absolute()}")
    print(f"Modo: {'DRY-RUN (simulação)' if dry_run else 'DELETAR ARQUIVOS'}")
    print(f"Manter últimos: {keep_last} checkpoints (além do best_model.pth)")
    print("=" * 80 + "\n")
    
    total_size_deleted = 0
    total_files_deleted = 0
    experiments_processed = 0
    
    # Para cada experimento
    for exp_dir in sorted(checkpoints_path.iterdir()):
        if not exp_dir.is_dir():
            continue
        
        experiments_processed += 1
        print(f"📁 {exp_dir.name}")
        
        # Lista todos os checkpoints
        checkpoints = []
        best_model = None
        
        for ckpt_file in exp_dir.glob('*.pth'):
            if ckpt_file.name == 'best_model.pth':
                best_model = ckpt_file
            else:
                checkpoints.append(ckpt_file)
        
        # Ordena por data de modificação (mais recentes primeiro)
        checkpoints.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        
        # Checkpoints a manter
        keep_files = set()
        if best_model:
            keep_files.add(best_model)
            print(f"   ✅ Mantém: {best_model.name} ({format_size(best_model.stat().st_size)})")
        
        # Mantém os N mais recentes
        for i, ckpt in enumerate(checkpoints[:keep_last]):
            keep_files.add(ckpt)
            print(f"   ✅ Mantém: {ckpt.name} ({format_size(ckpt.stat().st_size)})")
        
        # Checkpoints a deletar
        to_delete = [ckpt for ckpt in checkpoints if ckpt not in keep_files]
        
        if not to_delete:
            print(f"   ℹ️  Nenhum checkpoint para deletar\n")
            continue
        
        # Deleta
        exp_size_deleted = 0
        for ckpt in to_delete:
            file_size = ckpt.stat().st_size
            exp_size_deleted += file_size
            total_size_deleted += file_size
            total_files_deleted += 1
            
            if dry_run:
                print(f"   🗑️  Deletaria: {ckpt.name} ({format_size(file_size)})")
            else:
                ckpt.unlink()
                print(f"   ✅ Deletado: {ckpt.name} ({format_size(file_size)})")
        
        print(f"   💾 Espaço liberado: {format_size(exp_size_deleted)}\n")
    
    # Resumo
    print("=" * 80)
    print("📊 RESUMO")
    print("=" * 80)
    print(f"Experimentos processados: {experiments_processed}")
    print(f"Arquivos {'que seriam deletados' if dry_run else 'deletados'}: {total_files_deleted}")
    print(f"Espaço {'que seria liberado' if dry_run else 'liberado'}: {format_size(total_size_deleted)}")
    
    if dry_run:
        print("\n⚠️  MODO DRY-RUN: Nenhum arquivo foi deletado.")
        print("   Para deletar de verdade, use: --confirm")
    else:
        print("\n✅ Limpeza concluída!")
    
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description='Limpa checkpoints antigos mantendo apenas best_model.pth',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python utils/cleanup_checkpoints.py                # Dry-run (mostra o que seria deletado)
  python utils/cleanup_checkpoints.py --confirm      # Realmente deleta
  python utils/cleanup_checkpoints.py --keep-last 2  # Mantém 2 últimos + best_model.pth
        """
    )
    
    parser.add_argument(
        '--confirm',
        action='store_true',
        help='Realmente deleta os arquivos (padrão: dry-run)'
    )
    
    parser.add_argument(
        '--keep-last',
        type=int,
        default=0,
        help='Número de checkpoints recentes a manter (além do best_model.pth)'
    )
    
    parser.add_argument(
        '--dir',
        type=str,
        default='checkpoints',
        help='Diretório dos checkpoints (padrão: checkpoints)'
    )
    
    args = parser.parse_args()
    
    cleanup_checkpoints(
        checkpoints_dir=args.dir,
        dry_run=not args.confirm,
        keep_last=args.keep_last
    )


if __name__ == '__main__':
    main()
