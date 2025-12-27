"""
Utilidades para Preparação de Dados FGADR para U-Net
======================================================
Script com funções para converter polígonos YOLO em máscaras e fazer split correto
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import json
from sklearn.model_selection import train_test_split

class FGADRDataPrep:
    """Classe para preparação do dataset FGADR para treino U-Net"""
    
    def __init__(self, img_dir: str, lbl_dir: str, target_classes: List[int] = [1, 2]):
        """
        Args:
            img_dir: diretório com imagens
            lbl_dir: diretório com labels YOLO
            target_classes: classes a usar (default: [1, 2] para HE, EX)
        """
        self.img_dir = Path(img_dir)
        self.lbl_dir = Path(lbl_dir)
        self.target_classes = target_classes
        
        self.images = sorted([f for f in os.listdir(img_dir) if f.endswith('.jpg')])
        self.labels = sorted([f for f in os.listdir(lbl_dir) if f.endswith('.txt')])
        
        print(f"✓ Carregados {len(self.images)} imagens e {len(self.labels)} labels")
    
    def yolo_to_mask(self, label_path: Path, img_shape: Tuple[int, int], 
                     target_size: Tuple[int, int] = None) -> np.ndarray:
        """
        Converte anotações YOLO em máscara pixel-wise
        
        Args:
            label_path: caminho para arquivo .txt YOLO
            img_shape: (H, W) da imagem original
            target_size: (H, W) da máscara de saída (default: same as img_shape)
        
        Returns:
            mask: (H, W, num_classes) onde cada canal é uma classe binária
        """
        if target_size is None:
            target_size = img_shape
        
        # Criar máscara multi-canal
        mask = np.zeros((img_shape[0], img_shape[1], len(self.target_classes)), dtype=np.uint8)
        
        if not label_path.exists():
            if target_size != img_shape:
                mask = cv2.resize(mask, (target_size[1], target_size[0]), 
                                interpolation=cv2.INTER_NEAREST)
            return mask
        
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        for line in lines:
            parts = line.strip().split()
            if not parts:
                continue
            
            cls = int(parts[0])
            
            # Filtrar classes não desejadas
            if cls not in self.target_classes:
                continue
            
            # Parsear coordenadas
            coords = np.array([float(x) for x in parts[1:]], dtype=np.float32)
            coords = coords.reshape(-1, 2)
            
            # Desnormalizar coordenadas
            coords[:, 0] *= img_shape[1]  # x
            coords[:, 1] *= img_shape[0]  # y
            coords = coords.astype(np.int32)
            
            # Preencher polígono no canal correspondente
            channel_idx = self.target_classes.index(cls)
            # cv2.fillPoly precisa de uma máscara 2D temporária
            temp_mask = mask[:, :, channel_idx].copy()
            cv2.fillPoly(temp_mask, [coords], 1)
            mask[:, :, channel_idx] = temp_mask
        
        # Redimensionar se necessário
        if target_size != img_shape:
            mask = cv2.resize(mask, (target_size[1], target_size[0]), 
                            interpolation=cv2.INTER_NEAREST)
        
        return mask
    
    def get_exam_ids(self) -> Dict[str, List[str]]:
        """
        Agrupa patches por exame
        
        Returns:
            dict: {exam_id: [patch1.jpg, patch2.jpg, ...]}
        """
        exam_patches = {}
        for img in self.images:
            exam_id = img.split('_')[0]
            if exam_id not in exam_patches:
                exam_patches[exam_id] = []
            exam_patches[exam_id].append(img)
        
        return exam_patches
    
    def filter_by_classes(self, exam_patches: Dict[str, List[str]]) -> Dict[str, List[str]]:
        """
        Filtra exames que contêm pelo menos uma das classes alvo
        
        Args:
            exam_patches: dict de exame -> patches
        
        Returns:
            dict filtrado
        """
        filtered = {}
        
        for exam_id, patches in exam_patches.items():
            has_target_class = False
            
            for patch in patches:
                lbl_path = self.lbl_dir / patch.replace('.jpg', '.txt')
                
                if not lbl_path.exists():
                    continue
                
                with open(lbl_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if parts:
                            cls = int(parts[0])
                            if cls in self.target_classes:
                                has_target_class = True
                                break
                
                if has_target_class:
                    break
            
            if has_target_class:
                filtered[exam_id] = patches
        
        return filtered
    
    def split_by_exam(self, train_ratio: float = 0.7, val_ratio: float = 0.15, 
                     test_ratio: float = 0.15, random_state: int = 42,
                     filter_classes: bool = True) -> Tuple[List[str], List[str], List[str]]:
        """
        Faz split correto por exame (não patch!)
        
        Args:
            train_ratio: proporção de treino
            val_ratio: proporção de validação
            test_ratio: proporção de teste
            random_state: seed para reprodutibilidade
            filter_classes: se True, usa apenas exames com classes alvo
        
        Returns:
            (train_patches, val_patches, test_patches)
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios devem somar 1.0"
        
        # Agrupar por exame
        exam_patches = self.get_exam_ids()
        
        # Filtrar por classes se necessário
        if filter_classes:
            exam_patches = self.filter_by_classes(exam_patches)
            print(f"✓ Filtrados {len(exam_patches)} exames com classes {self.target_classes}")
        
        exam_ids = list(exam_patches.keys())
        
        # Split 1: train vs (val+test)
        train_exams, temp_exams = train_test_split(
            exam_ids, 
            test_size=(val_ratio + test_ratio),
            random_state=random_state
        )
        
        # Split 2: val vs test
        val_size = val_ratio / (val_ratio + test_ratio)
        val_exams, test_exams = train_test_split(
            temp_exams,
            test_size=(1 - val_size),
            random_state=random_state
        )
        
        # Coletar patches de cada split
        train_patches = [p for e in train_exams for p in exam_patches[e]]
        val_patches = [p for e in val_exams for p in exam_patches[e]]
        test_patches = [p for e in test_exams for p in exam_patches[e]]
        
        print(f"\n✓ Split realizado:")
        print(f"  Train: {len(train_exams):3d} exames, {len(train_patches):4d} patches")
        print(f"  Val:   {len(val_exams):3d} exames, {len(val_patches):4d} patches")
        print(f"  Test:  {len(test_exams):3d} exames, {len(test_patches):4d} patches")
        
        return train_patches, val_patches, test_patches
    
    def save_split(self, train_patches: List[str], val_patches: List[str], 
                   test_patches: List[str], output_dir: str = "splits"):
        """
        Salva splits em arquivos txt
        
        Args:
            train_patches, val_patches, test_patches: listas de nomes de patches
            output_dir: diretório para salvar os splits
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        for name, patches in [('train', train_patches), 
                             ('val', val_patches), 
                             ('test', test_patches)]:
            output_file = output_dir / f"{name}.txt"
            with open(output_file, 'w') as f:
                for patch in sorted(patches):
                    f.write(f"{patch}\n")
            
            print(f"✓ Salvo {output_file} ({len(patches)} patches)")
    
    def visualize_sample(self, img_name: str, target_size: Tuple[int, int] = (512, 512),
                        save_path: str = None):
        """
        Visualiza uma amostra: imagem + máscaras sobrepostas
        
        Args:
            img_name: nome do arquivo de imagem
            target_size: tamanho alvo para redimensionar
            save_path: se fornecido, salva a visualização
        """
        import matplotlib.pyplot as plt
        
        # Carregar imagem
        img_path = self.img_dir / img_name
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        
        # Gerar máscara
        lbl_path = self.lbl_dir / img_name.replace('.jpg', '.txt')
        mask = self.yolo_to_mask(lbl_path, (h, w), target_size)
        
        # Redimensionar imagem para match
        if (h, w) != target_size:
            img_resized = cv2.resize(img, (target_size[1], target_size[0]))
        else:
            img_resized = img
        
        # Plotar
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        # Imagem original
        axes[0].imshow(img_resized)
        axes[0].set_title("Imagem Original")
        axes[0].axis('off')
        
        # Máscara HE
        axes[1].imshow(img_resized)
        if mask.shape[2] > 0:
            axes[1].imshow(mask[:, :, 0], alpha=0.5, cmap='Reds')
            axes[1].set_title(f"HE Mask (pixels: {mask[:,:,0].sum()})")
        axes[1].axis('off')
        
        # Máscara EX
        axes[2].imshow(img_resized)
        if mask.shape[2] > 1:
            axes[2].imshow(mask[:, :, 1], alpha=0.5, cmap='Blues')
            axes[2].set_title(f"EX Mask (pixels: {mask[:,:,1].sum()})")
        axes[2].axis('off')
        
        # Ambas sobrepostas
        axes[3].imshow(img_resized)
        if mask.shape[2] > 0:
            combined = np.zeros((*target_size, 3))
            combined[:, :, 0] = mask[:, :, 0]  # HE em vermelho
            if mask.shape[2] > 1:
                combined[:, :, 2] = mask[:, :, 1]  # EX em azul
            axes[3].imshow(combined, alpha=0.5)
            axes[3].set_title("HE (red) + EX (blue)")
        axes[3].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Visualização salva em {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def generate_dataset_summary(self) -> Dict:
        """
        Gera estatísticas completas do dataset
        
        Returns:
            dict com estatísticas
        """
        exam_patches = self.get_exam_ids()
        filtered = self.filter_by_classes(exam_patches)
        
        stats = {
            'total_images': len(self.images),
            'total_labels': len(self.labels),
            'total_exams': len(exam_patches),
            'exams_with_target_classes': len(filtered),
            'target_classes': self.target_classes,
            'patches_per_exam': {
                'mean': float(np.mean([len(v) for v in exam_patches.values()])),
                'median': float(np.median([len(v) for v in exam_patches.values()])),
                'min': int(np.min([len(v) for v in exam_patches.values()])),
                'max': int(np.max([len(v) for v in exam_patches.values()])),
            }
        }
        
        return stats


def main():
    """Exemplo de uso"""
    
    # Inicializar
    prep = FGADRDataPrep(
        img_dir="train/images",
        lbl_dir="train/labels",
        target_classes=[1, 2]  # HE, EX
    )
    
    # Fazer split
    train, val, test = prep.split_by_exam(
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15,
        filter_classes=True
    )
    
    # Salvar splits
    prep.save_split(train, val, test, output_dir="splits")
    
    # Visualizar amostras
    print("\n✓ Gerando visualizações de amostras...")
    os.makedirs("visualizations", exist_ok=True)
    
    for i, patch in enumerate(train[:5]):  # 5 primeiras do train
        prep.visualize_sample(
            patch, 
            target_size=(512, 512),
            save_path=f"visualizations/sample_train_{i+1}.png"
        )
    
    # Estatísticas
    stats = prep.generate_dataset_summary()
    with open("prep_stats.json", 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("\n✓ Preparação concluída!")
    print("  - Splits salvos em: splits/")
    print("  - Visualizações em: visualizations/")
    print("  - Estatísticas em: prep_stats.json")


if __name__ == "__main__":
    main()
