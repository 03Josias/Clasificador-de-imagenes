"""
data/dataset.py
Gestión de dataset Caltech-101 para PyTorch.
Carga, filtrado de clases, transformaciones y creación de DataLoaders.
"""

import os
import sys
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Callable
import random

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision
from torchvision import datasets, transforms
from PIL import Image

# Importar configuración
sys.path.append(str(Path(__file__).parent.parent))
from config import (
    config, 
    DATASET_CONFIG, 
    TRAINING_CONFIG, 
    MODEL_CONFIG,
    PATHS
)


def pil_loader(path: str) -> Image.Image:
    """Loader personalizado que intenta abrir cualquier archivo como imagen."""
    return Image.open(path).convert('RGB')


class FilteredImageFolder(Dataset):
    """
    Dataset personalizado que carga solo clases específicas de un directorio.
    Similar a ImageFolder pero filtrando clases desde el inicio.
    """
    
    def __init__(self, 
                 root: str,
                 selected_classes: List[str],
                 transform: Optional[Callable] = None,
                 loader: Callable = pil_loader):
        """
        Args:
            root: Directorio raíz con subcarpetas por clase
            selected_classes: Lista de nombres de clases a cargar
            transform: Transformaciones a aplicar
            loader: Función para cargar imágenes
        """
        self.root = Path(root)
        self.selected_classes = sorted(selected_classes)
        self.transform = transform
        self.loader = loader
        
        # Crear mapeo clase -> índice
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.selected_classes)}
        self.idx_to_class = {idx: cls_name for cls_name, idx in self.class_to_idx.items()}
        
        # Cargar samples (ruta, label_idx)
        self.samples = []
        self._load_samples()
        
        print(f"   FilteredImageFolder: {len(self.samples)} imágenes de {len(self.selected_classes)} clases")
    
    def _load_samples(self):
        """Carga las rutas de imágenes para las clases seleccionadas."""
        for class_name in self.selected_classes:
            class_dir = self.root / class_name
            
            if not class_dir.exists():
                print(f"   ⚠️  Advertencia: No existe {class_dir}")
                continue
            
            # Encontrar todos los archivos de imagen
            for file_path in class_dir.iterdir():
                if file_path.is_file():
                    # Intentar verificar que es imagen
                    try:
                        # Verificación rápida: abrir y cerrar
                        with Image.open(file_path) as img:
                            img.verify()
                        label_idx = self.class_to_idx[class_name]
                        self.samples.append((str(file_path), label_idx))
                    except:
                        # Si no es imagen válida, ignorar
                        pass
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = self.loader(path)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class TransformDataset(Dataset):
    """
    Wrapper que aplica transformaciones a un dataset base.
    """
    
    def __init__(self, base_dataset: Dataset, transform: Callable):
        self.base_dataset = base_dataset
        self.transform = transform
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        
        # Si la imagen ya es tensor (del dataset base), convertir a PIL primero
        if isinstance(image, torch.Tensor):
            image = transforms.ToPILImage()(image)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class DatasetManager:
    """
    Gestor completo del dataset Caltech-101.
    Maneja carga, filtrado de clases, splits y DataLoaders.
    """
    
    def __init__(self, root_dir: Optional[Path] = None):
        self.root_dir = Path(root_dir) if root_dir else PATHS.DATASET_ROOT
        self.selected_classes = DATASET_CONFIG.SELECTED_CLASSES
        self.image_size = MODEL_CONFIG.IMAGE_SIZE
        self.batch_size = TRAINING_CONFIG.BATCH_SIZE
        self.num_workers = 0 if sys.platform == 'win32' else 4
        self.seed = DATASET_CONFIG.RANDOM_SEED
        
        self.full_dataset: Optional[FilteredImageFolder] = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self.class_to_idx: Dict[str, int] = {}
        self.idx_to_class: Dict[int, str] = {}
        self.num_classes = len(self.selected_classes)
        
        self._set_seeds()
        
        print(f"📁 DatasetManager inicializado")
        print(f"   Raíz: {self.root_dir}")
        print(f"   Clases seleccionadas: {self.num_classes}")
    
    def _set_seeds(self):
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
    
    def verificar_dataset(self) -> Tuple[bool, str]:
        if not self.root_dir.exists():
            return False, f"❌ No existe directorio: {self.root_dir}"
        
        clases_encontradas = []
        clases_faltantes = []
        
        for clase in self.selected_classes:
            clase_path = self.root_dir / clase
            if clase_path.exists() and clase_path.is_dir():
                archivos = [f for f in clase_path.iterdir() if f.is_file()]
                clases_encontradas.append((clase, len(archivos)))
            else:
                clases_faltantes.append(clase)
        
        if clases_faltantes:
            return False, (f"❌ Clases faltantes: {clases_faltantes}\n"
                          f"   Encontradas: {[c[0] for c in clases_encontradas]}")
        
        total_imagenes = sum(c[1] for c in clases_encontradas)
        return True, f"✅ Dataset OK: {total_imagenes} imágenes en {len(clases_encontradas)} clases"
    
    def _get_transforms(self, mode: str = 'train') -> transforms.Compose:
        aug_config = TRAINING_CONFIG.AUGMENTATION
        norm_config = aug_config['normalize']
    
        transform_list = [transforms.Resize(self.image_size)]
    
        if mode == 'train':
            if aug_config.get('random_crop', False):
                transform_list.append(transforms.RandomCrop(self.image_size, padding=4))
            if aug_config.get('rotation', 0) > 0:
                transform_list.append(transforms.RandomRotation(aug_config['rotation']))
            if aug_config.get('horizontal_flip', False):
                transform_list.append(transforms.RandomHorizontalFlip(p=0.5))
        
            jitter = aug_config.get('color_jitter', {})
            if any(jitter.values()):
                transform_list.append(transforms.ColorJitter(
                    brightness=jitter.get('brightness', 0),
                    contrast=jitter.get('contrast', 0),
                    saturation=jitter.get('saturation', 0),
                    hue=0.1
                ))
        else:
            transform_list.append(transforms.CenterCrop(self.image_size))
    
        transform_list.extend([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=norm_config['mean'],
                std=norm_config['std']
            )
        ])
    
        return transforms.Compose(transform_list)
    
    def cargar_dataset(self) -> None:
        print(f"\n🔄 Cargando dataset desde: {self.root_dir}")
        
        ok, msg = self.verificar_dataset()
        print(msg)
        if not ok:
            raise RuntimeError("Dataset no disponible.")
        
        # Usar FilteredImageFolder que solo carga clases seleccionadas
        self.full_dataset = FilteredImageFolder(
            root=str(self.root_dir),
            selected_classes=self.selected_classes,
            transform=None
        )
        
        # Guardar mapeos
        self.class_to_idx = self.full_dataset.class_to_idx
        self.idx_to_class = self.full_dataset.idx_to_class
        
        print(f"✅ Dataset cargado: {len(self.full_dataset)} muestras")
    
    def crear_dataloaders(self) -> Tuple[DataLoader, DataLoader, DataLoader]:
        if self.full_dataset is None:
            raise RuntimeError("Debe llamar cargar_dataset() primero")
        
        total_size = len(self.full_dataset)
        train_size = int(DATASET_CONFIG.TRAIN_SPLIT * total_size)
        val_size = int(DATASET_CONFIG.VAL_SPLIT * total_size)
        test_size = total_size - train_size - val_size
        
        print(f"\n✂️  Dividiendo dataset ({total_size} muestras):")
        print(f"   Train: {train_size} ({DATASET_CONFIG.TRAIN_SPLIT:.0%})")
        print(f"   Val:   {val_size} ({DATASET_CONFIG.VAL_SPLIT:.0%})")
        print(f"   Test:  {test_size} ({test_size/total_size:.0%})")
        
        # Split aleatorio
        generator = torch.Generator().manual_seed(self.seed)
        train_subset, val_subset, test_subset = random_split(
            self.full_dataset, 
            [train_size, val_size, test_size],
            generator=generator
        )
        
        # Aplicar transforms específicos a cada split
        self.train_dataset = TransformDataset(train_subset, self._get_transforms('train'))
        self.val_dataset = TransformDataset(val_subset, self._get_transforms('val'))
        self.test_dataset = TransformDataset(test_subset, self._get_transforms('test'))
        
        # Crear DataLoaders
        common_kwargs = {
            'batch_size': self.batch_size,
            'num_workers': self.num_workers,
            'pin_memory': True if TRAINING_CONFIG.DEVICE == 'cuda' else False,
        }
        
        train_loader = DataLoader(
            self.train_dataset, shuffle=True, drop_last=True, **common_kwargs
        )
        val_loader = DataLoader(
            self.val_dataset, shuffle=False, drop_last=False, **common_kwargs
        )
        test_loader = DataLoader(
            self.test_dataset, shuffle=False, drop_last=False, **common_kwargs
        )
        
        print(f"\n✅ DataLoaders creados (batch_size={self.batch_size})")
        
        return train_loader, val_loader, test_loader
    
    def obtener_info_dataset(self) -> Dict:
        info = {
            'root_dir': str(self.root_dir),
            'num_classes': self.num_classes,
            'classes': self.selected_classes,
            'class_to_idx': self.class_to_idx,
            'image_size': self.image_size,
            'batch_size': self.batch_size,
            'total_samples': len(self.full_dataset) if self.full_dataset else 0,
        }
        return info
    
    def imprimir_resumen(self):
        info = self.obtener_info_dataset()
        print("\n" + "="*60)
        print("RESUMEN DEL DATASET")
        print("="*60)
        print(f"Directorio:     {info['root_dir']}")
        print(f"Clases:         {info['num_classes']}")
        print(f"Tamaño imagen:  {info['image_size']}")
        print(f"Batch size:     {info['batch_size']}")
        print(f"\nMapeo de clases:")
        for cls, idx in info['class_to_idx'].items():
            print(f"   {idx}: {cls}")
        print("="*60)
    
    def obtener_clase_por_indice(self, idx: int) -> str:
        return self.idx_to_class.get(idx, "desconocida")


def test_dataset():
    """Función de prueba."""
    print("\n" + "="*60)
    print("TEST DE DATASET MANAGER")
    print("="*60)
    
    try:
        dm = DatasetManager()
        ok, msg = dm.verificar_dataset()
        print(f"\n{msg}")
        
        if not ok:
            return
        
        dm.cargar_dataset()
        dm.imprimir_resumen()
        
        train_loader, val_loader, test_loader = dm.crear_dataloaders()
        
        print(f"\n🧪 Testeando carga de batches...")
        for i, (images, labels) in enumerate(train_loader):
            print(f"   Batch {i+1}: imágenes {images.shape}, labels {labels.shape}")
            print(f"   Rango labels: {labels.min().item()} - {labels.max().item()}")
            print(f"   Clases: {[dm.obtener_clase_por_indice(l.item()) for l in labels[:5]]}")
            if i >= 2:
                break
        
        print("\n✅ Test completado exitosamente")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_dataset()