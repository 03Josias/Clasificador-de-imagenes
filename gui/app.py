"""
gui/app.py
Interfaz gráfica de usuario (GUI) para el Sistema de Clasificación de Imágenes.
Implementada con Tkinter, permite cargar imágenes, ver predicciones,
consultar estadísticas y reentrenar el modelo.
"""

import sys
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from pathlib import Path
from PIL import Image, ImageTk
import threading
from datetime import datetime
from typing import Optional, Tuple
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

import torch
import torchvision.transforms as transforms
import numpy as np

# Importar módulos del proyecto
sys.path.append(str(Path(__file__).parent.parent))
from config import config, PATHS, GUI_CONFIG, DATASET_CONFIG, MODEL_CONFIG, TRAINING_CONFIG
from model.cnn import crear_modelo, CNNCaltech101
from model.trainer import crear_trainer
from data.database import DatabaseManager
from data.dataset import DatasetManager


class ImageClassifierApp:
    """
    Aplicación de escritorio para clasificación de imágenes con CNN.
    """
    
    def __init__(self, root: tk.Tk):
        """
        Inicializa la aplicación GUI.
        
        Args:
            root: Ventana raíz de Tkinter
        """
        self.root = root
        self.root.title("Sistema de Clasificación de Imágenes - CNN Caltech-101")
        self.root.geometry(f"{GUI_CONFIG.WINDOW_WIDTH}x{GUI_CONFIG.WINDOW_HEIGHT}")
        self.root.minsize(GUI_CONFIG.MIN_WIDTH, GUI_CONFIG.MIN_HEIGHT)
        
        # Configurar tema y estilos
        self._configurar_estilos()
        
        # Variables de estado
        self.modelo: Optional[CNNCaltech101] = None
        self.db: Optional[DatabaseManager] = None
        self.imagen_actual: Optional[Image.Image] = None
        self.ruta_imagen_actual: Optional[str] = None
        self.dispositivo = config.get_device()
        
        # Transformación para inferencia
        self.transform = transforms.Compose([
            transforms.Resize(MODEL_CONFIG.IMAGE_SIZE),
            transforms.CenterCrop(MODEL_CONFIG.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=TRAINING_CONFIG.AUGMENTATION['normalize']['mean'],
                std=TRAINING_CONFIG.AUGMENTATION['normalize']['std']
            )
        ])
        
        # Inicializar componentes
        self._inicializar_db()
        self._cargar_modelo()
        self._crear_widgets()
        
        print("✅ Aplicación inicializada correctamente")
    
    def _configurar_estilos(self):
        """Configura estilos visuales de la aplicación."""
        self.theme = GUI_CONFIG.THEME
        
        # Configurar colores de fondo
        self.root.configure(bg=self.theme['background'])
        
        # Estilo para ttk
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Configurar estilos personalizados
        self.style.configure(
            'Title.TLabel',
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['title'], 'bold'),
            foreground=self.theme['primary'],
            background=self.theme['background']
        )
        
        self.style.configure(
            'Header.TLabel',
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['header'], 'bold'),
            foreground=self.theme['text'],
            background=self.theme['background']
        )
        
        self.style.configure(
            'Card.TFrame',
            background=self.theme['surface'],
            relief='solid',
            borderwidth=1
        )
        
        self.style.configure(
            'Primary.TButton',
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['normal']),
            background=self.theme['primary'],
            foreground='white'
        )
        
        self.style.configure(
            'Success.TButton',
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['normal']),
            background=self.theme['success'],
            foreground='white'
        )
        
        self.style.configure(
            'Danger.TButton',
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['normal']),
            background=self.theme['danger'],
            foreground='white'
        )
    
    def _inicializar_db(self):
        """Inicializa conexión a base de datos."""
        try:
            self.db = DatabaseManager()
            print("✅ Base de datos conectada")
        except Exception as e:
            print(f"⚠️  Error al conectar BD: {e}")
            self.db = None
    
    def _cargar_modelo(self):
        """Carga el modelo entrenado o crea uno nuevo."""
        try:
            # Intentar cargar modelo guardado
            ruta_modelo = PATHS.MODELS_DIR / "mejor_modelo.pth"
            if ruta_modelo.exists():
                self.modelo = crear_modelo(self.dispositivo)
                self.modelo.cargar(ruta_modelo)
                self.modelo.eval()
                print(f"✅ Modelo cargado: {ruta_modelo}")
            else:
                # Crear modelo nuevo (sin entrenar)
                self.modelo = crear_modelo(self.dispositivo)
                self.modelo.eval()
                print("⚠️  No se encontró modelo entrenado. Usando modelo nuevo.")
                
        except Exception as e:
            print(f"❌ Error al cargar modelo: {e}")
            self.modelo = None
    
    def _crear_widgets(self):
        """Crea y organiza todos los widgets de la interfaz."""
        # Frame principal con dos columnas
        self.main_frame = ttk.Frame(self.root, padding="20")
        self.main_frame.grid(row=0, column=0, sticky="nsew")
        
        # Configurar grid
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        self.main_frame.columnconfigure(0, weight=1)  # Columna izquierda
        self.main_frame.columnconfigure(1, weight=1)  # Columna derecha
        self.main_frame.rowconfigure(1, weight=1)
        
        # Título
        self._crear_titulo()
        
        # Panel izquierdo: Carga y visualización
        self._crear_panel_izquierdo()
        
        # Panel derecho: Resultados y estadísticas
        self._crear_panel_derecho()
        
        # Barra de estado
        self._crear_barra_estado()
    
    def _crear_titulo(self):
        """Crea el título de la aplicación."""
        title_frame = ttk.Frame(self.main_frame)
        title_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 20))
        
        ttk.Label(
            title_frame,
            text="🔍 Sistema de Clasificación de Imágenes",
            style='Title.TLabel'
        ).pack()
        
        ttk.Label(
            title_frame,
            text=f"Modelo CNN con {DATASET_CONFIG.num_classes} clases | Dispositivo: {self.dispositivo}",
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['normal']),
            foreground=self.theme['text_secondary'],
            background=self.theme['background']
        ).pack()
    
    def _crear_panel_izquierdo(self):
        """Crea panel de carga y visualización de imágenes."""
        left_frame = ttk.LabelFrame(
            self.main_frame,
            text="Carga de Imagen",
            padding="15"
        )
        left_frame.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        left_frame.columnconfigure(0, weight=1)
        
        # Botón cargar imagen
        self.btn_cargar = ttk.Button(
            left_frame,
            text="📁 Cargar Imagen",
            command=self._cargar_imagen,
            style='Primary.TButton'
        )
        self.btn_cargar.grid(row=0, column=0, sticky="ew", pady=(0, 15))
        
        # Canvas para mostrar imagen
        self.canvas_frame = ttk.Frame(left_frame, relief='solid', borderwidth=1)
        self.canvas_frame.grid(row=1, column=0, sticky="nsew", pady=(0, 15))
        self.canvas_frame.rowconfigure(0, weight=1)
        self.canvas_frame.columnconfigure(0, weight=1)
        
        self.canvas = tk.Canvas(
            self.canvas_frame,
            width=400,
            height=400,
            bg=self.theme['surface'],
            highlightthickness=0
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        
        # Texto placeholder
        self.canvas.create_text(
            200, 200,
            text="Sin imagen cargada\nHaz clic en 'Cargar Imagen'",
            fill=self.theme['text_secondary'],
            font=(GUI_CONFIG.FONT_FAMILY, 12),
            justify='center'
        )
        
        # Información de imagen
        self.lbl_info_imagen = ttk.Label(
            left_frame,
            text="",
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['small']),
            foreground=self.theme['text_secondary']
        )
        self.lbl_info_imagen.grid(row=2, column=0, sticky="w")
    
    def _crear_panel_derecho(self):
        """Crea panel de resultados y controles."""
        right_frame = ttk.LabelFrame(
            self.main_frame,
            text="Resultados y Acciones",
            padding="15"
        )
        right_frame.grid(row=1, column=1, sticky="nsew", padx=(10, 0))
        right_frame.columnconfigure(0, weight=1)
        
        # Frame de predicción
        pred_frame = ttk.LabelFrame(right_frame, text="Predicción", padding="10")
        pred_frame.grid(row=0, column=0, sticky="ew", pady=(0, 15))
        pred_frame.columnconfigure(0, weight=1)
        
        # Clase predicha
        ttk.Label(
            pred_frame,
            text="Clase Predicha:",
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['normal'], 'bold')
        ).grid(row=0, column=0, sticky="w")
        
        self.lbl_clase = ttk.Label(
            pred_frame,
            text="---",
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['header'], 'bold'),
            foreground=self.theme['primary']
        )
        self.lbl_clase.grid(row=1, column=0, sticky="w", pady=(5, 10))
        
        # Confianza
        ttk.Label(
            pred_frame,
            text="Confianza:",
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['normal'])
        ).grid(row=2, column=0, sticky="w")
        
        self.lbl_confianza = ttk.Label(
            pred_frame,
            text="---",
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['normal']),
            foreground=self.theme['text']
        )
        self.lbl_confianza.grid(row=3, column=0, sticky="w", pady=(5, 10))
        
        # Barra de progreso de confianza
        self.progress_confianza = ttk.Progressbar(
            pred_frame,
            orient='horizontal',
            length=200,
            mode='determinate',
            maximum=100
        )
        self.progress_confianza.grid(row=4, column=0, sticky="ew")
        
        # Botón guardar predicción
        self.btn_guardar = ttk.Button(
            pred_frame,
            text="💾 Guardar en BD",
            command=self._guardar_prediccion,
            state='disabled'
        )
        self.btn_guardar.grid(row=5, column=0, sticky="ew", pady=(15, 0))
        
        # Frame de estadísticas
        stats_frame = ttk.LabelFrame(right_frame, text="Estadísticas", padding="10")
        stats_frame.grid(row=1, column=0, sticky="ew", pady=(0, 15))
        stats_frame.columnconfigure(0, weight=1)
        
        self.btn_stats = ttk.Button(
            stats_frame,
            text="📊 Ver Estadísticas",
            command=self._mostrar_estadisticas
        )
        self.btn_stats.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        
        self.btn_historial = ttk.Button(
            stats_frame,
            text="📜 Ver Historial",
            command=self._mostrar_historial
        )
        self.btn_historial.grid(row=1, column=0, sticky="ew", pady=(0, 5))
        
        # Frame de entrenamiento
        train_frame = ttk.LabelFrame(right_frame, text="Entrenamiento", padding="10")
        train_frame.grid(row=2, column=0, sticky="ew")
        train_frame.columnconfigure(0, weight=1)
        
        self.btn_entrenar = ttk.Button(
            train_frame,
            text="🚀 Reentrenar Modelo",
            command=self._iniciar_entrenamiento,
            style='Success.TButton'
        )
        self.btn_entrenar.grid(row=0, column=0, sticky="ew", pady=(0, 5))
        
        self.lbl_estado_entrenamiento = ttk.Label(
            train_frame,
            text="Estado: Listo",
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['small']),
            foreground=self.theme['text_secondary']
        )
        self.lbl_estado_entrenamiento.grid(row=1, column=0, sticky="w")
    
    def _crear_barra_estado(self):
        """Crea barra de estado inferior."""
        self.status_bar = ttk.Label(
            self.root,
            text="Listo",
            relief='sunken',
            anchor='w',
            font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['small'])
        )
        self.status_bar.grid(row=1, column=0, sticky="ew")
    
    def _actualizar_estado(self, mensaje: str):
        """Actualiza mensaje en barra de estado."""
        self.status_bar.config(text=mensaje)
        self.root.update_idletasks()
    
    def _cargar_imagen(self):
        """Abre diálogo para seleccionar y cargar imagen."""
        ruta = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp *.gif"),
                ("Todos los archivos", "*.*")
            ]
        )
        
        if not ruta:
            return
        
        try:
            # Cargar imagen
            self.imagen_actual = Image.open(ruta).convert('RGB')
            self.ruta_imagen_actual = ruta
            
            # Mostrar en canvas
            self._mostrar_imagen_canvas(self.imagen_actual)
            
            # Actualizar info
            nombre = Path(ruta).name
            tamaño = self.imagen_actual.size
            self.lbl_info_imagen.config(text=f"{nombre} | {tamaño[0]}x{tamaño[1]} px")
            
            # Realizar predicción
            self._predecir()
            
            self._actualizar_estado(f"Imagen cargada: {nombre}")
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar la imagen:\n{str(e)}")
            self._actualizar_estado("Error al cargar imagen")
    
    def _mostrar_imagen_canvas(self, imagen: Image.Image):
        """Muestra imagen redimensionada en el canvas."""
        # Limpiar canvas
        self.canvas.delete("all")
        
        # Redimensionar manteniendo aspecto
        max_size = GUI_CONFIG.PREVIEW_MAX_SIZE
        imagen.thumbnail(max_size, Image.Resampling.LANCZOS)
        
        # Convertir para Tkinter
        foto = ImageTk.PhotoImage(imagen)
        
        # Guardar referencia para evitar garbage collection
        self.foto_canvas = foto
        
        # Mostrar centrada
        x = max_size[0] // 2
        y = max_size[1] // 2
        self.canvas.create_image(x, y, image=foto, anchor='center')
        
        # Ajustar tamaño canvas
        self.canvas.config(width=max_size[0], height=max_size[1])
    
    def _predecir(self):
        """Realiza predicción con el modelo cargado."""
        if self.modelo is None:
            messagebox.showwarning("Advertencia", "No hay modelo disponible")
            return
        
        if self.imagen_actual is None:
            return
        
        try:
            # Preprocesar imagen
            img_tensor = self.transform(self.imagen_actual).unsqueeze(0)
            img_tensor = img_tensor.to(self.dispositivo)
            
            # Inferencia
            self.modelo.eval()
            with torch.no_grad():
                logits = self.modelo(img_tensor)
                probabilidades = torch.softmax(logits, dim=1)
            
            # Obtener predicción
            confianza, clase_idx = torch.max(probabilidades, dim=1)
            clase_idx = clase_idx.item()
            confianza = confianza.item()
            
            # Mapear a nombre de clase
            clase_nombre = DATASET_CONFIG.get_idx_to_class().get(clase_idx, "Desconocida")
            
            # Actualizar UI
            self.lbl_clase.config(text=clase_nombre.upper())
            self.lbl_confianza.config(text=f"{confianza:.2%}")
            self.progress_confianza['value'] = confianza * 100
            
            # Color según confianza
            if confianza < GUI_CONFIG.SHOW_CONFIDENCE_THRESHOLD:
                self.lbl_confianza.config(foreground=self.theme['danger'])
            else:
                self.lbl_confianza.config(foreground=self.theme['success'])
            
            # Habilitar guardar
            self.btn_guardar.config(state='normal')
            self.prediccion_actual = {
                'clase': clase_nombre,
                'confianza': confianza,
                'clase_idx': clase_idx
            }
            
            self._actualizar_estado(f"Predicción: {clase_nombre} ({confianza:.2%})")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error en predicción:\n{str(e)}")
            self._actualizar_estado("Error en predicción")
    
    def _guardar_prediccion(self):
        """Guarda predicción actual en base de datos."""
        if self.db is None:
            messagebox.showwarning("Advertencia", "Base de datos no disponible")
            return
        
        if not hasattr(self, 'prediccion_actual'):
            return
        
        try:
            self.db.insertar_prediccion(
                nombre_imagen=Path(self.ruta_imagen_actual).name,
                ruta_imagen=self.ruta_imagen_actual,
                clase_predicha=self.prediccion_actual['clase'],
                confianza=self.prediccion_actual['confianza'],
                modelo_usado="mejor_modelo.pth"
            )
            
            messagebox.showinfo("Éxito", "Predicción guardada en base de datos")
            self._actualizar_estado("Predicción guardada")
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo guardar:\n{str(e)}")
    
    def _mostrar_estadisticas(self):
        """Muestra ventana con estadísticas del sistema."""
        if self.db is None:
            messagebox.showwarning("Advertencia", "Base de datos no disponible")
            return
        
        try:
            # Obtener métricas
            metricas = self.db.obtener_metricas_resumen()
            stats_clase = self.db.obtener_estadisticas_por_clase()
            
            # Crear ventana
            ventana = tk.Toplevel(self.root)
            ventana.title("Estadísticas del Sistema")
            ventana.geometry("600x500")
            ventana.configure(bg=self.theme['background'])
            
            # Título
            ttk.Label(
                ventana,
                text="📊 Estadísticas Generales",
                style='Header.TLabel'
            ).pack(pady=10)
            
            # Frame métricas generales
            frame_general = ttk.LabelFrame(ventana, text="Resumen", padding=10)
            frame_general.pack(fill='x', padx=20, pady=5)
            
            for key, value in metricas.items():
                if key != 'timestamp':
                    ttk.Label(
                        frame_general,
                        text=f"{key}: {value}",
                        font=(GUI_CONFIG.FONT_FAMILY, GUI_CONFIG.FONT_SIZES['normal'])
                    ).pack(anchor='w')
            
            # Frame por clase
            frame_clases = ttk.LabelFrame(ventana, text="Por Clase", padding=10)
            frame_clases.pack(fill='both', expand=True, padx=20, pady=5)
            
            # Treeview para clases
            tree = ttk.Treeview(
                frame_clases,
                columns=('clase', 'total', 'confianza'),
                show='headings'
            )
            tree.heading('clase', text='Clase')
            tree.heading('total', text='Predicciones')
            tree.heading('confianza', text='Confianza Promedio')
            tree.column('clase', width=150)
            tree.column('total', width=100)
            tree.column('confianza', width=150)
            
            for stat in stats_clase:
                tree.insert('', 'end', values=(
                    stat['clase_predicha'],
                    stat['total_predicciones'],
                    f"{stat['confianza_promedio']:.2%}"
                ))
            
            tree.pack(fill='both', expand=True)
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudieron cargar estadísticas:\n{str(e)}")
    
    def _mostrar_historial(self):
        """Muestra ventana con historial de predicciones."""
        if self.db is None:
            messagebox.showwarning("Advertencia", "Base de datos no disponible")
            return
        
        try:
            historial = self.db.obtener_historial(limite=50)
            
            ventana = tk.Toplevel(self.root)
            ventana.title("Historial de Predicciones")
            ventana.geometry("700x500")
            
            # Treeview
            tree = ttk.Treeview(
                ventana,
                columns=('fecha', 'imagen', 'clase', 'confianza'),
                show='headings'
            )
            tree.heading('fecha', text='Fecha')
            tree.heading('imagen', text='Imagen')
            tree.heading('clase', text='Clase')
            tree.heading('confianza', text='Confianza')
            
            for h in historial:
                tree.insert('', 'end', values=(
                    h['fecha'][:19],  # Truncar timestamp
                    h['nombre_imagen'][:30],  # Truncar nombre largo
                    h['clase_predicha'],
                    f"{h['confianza']:.2%}"
                ))
            
            tree.pack(fill='both', expand=True, padx=10, pady=10)
            
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar historial:\n{str(e)}")
    
    def _iniciar_entrenamiento(self):
        """Inicia proceso de reentrenamiento en thread separado."""
        respuesta = messagebox.askyesno(
            "Confirmar",
            "¿Deseas reentrenar el modelo?\nEste proceso puede tomar varios minutos."
        )
        
        if not respuesta:
            return
        
        # Deshabilitar botón
        self.btn_entrenar.config(state='disabled')
        self.lbl_estado_entrenamiento.config(
            text="Estado: Preparando...",
            foreground=self.theme['secondary']
        )
        
        # Ejecutar en thread para no bloquear GUI
        thread = threading.Thread(target=self._ejecutar_entrenamiento)
        thread.daemon = True
        thread.start()
    
    def _ejecutar_entrenamiento(self):
        """Ejecuta el entrenamiento (en thread separado)."""
        try:
            # Actualizar estado
            self.root.after(0, lambda: self.lbl_estado_entrenamiento.config(
                text="Estado: Cargando dataset...",
                foreground=self.theme['secondary']
            ))
            
            # Cargar dataset
            dm = DatasetManager()
            ok, msg = dm.verificar_dataset()
            
            if not ok:
                self.root.after(0, lambda: messagebox.showerror(
                    "Error", f"Dataset no disponible:\n{msg}"
                ))
                self.root.after(0, self._finalizar_entrenamiento_ui)
                return
            
            dm.cargar_dataset()
            train_loader, val_loader, _ = dm.crear_dataloaders()
            
            # Actualizar estado
            self.root.after(0, lambda: self.lbl_estado_entrenamiento.config(
                text="Estado: Entrenando...",
                foreground=self.theme['secondary']
            ))
            
            # Crear modelo y trainer
            modelo = crear_modelo(self.dispositivo)
            trainer = crear_trainer(modelo, train_loader, val_loader, usar_db=True)
            
            # Entrenar
            resultados = trainer.entrenar()
            
            # Recargar modelo entrenado
            self.modelo = modelo
            self.modelo.eval()
            
            # Actualizar UI
            mensaje = f"Entrenamiento completado!\nMejor val acc: {resultados['best_val_acc']:.2%}"
            self.root.after(0, lambda: messagebox.showinfo("Éxito", mensaje))
            
        except Exception as e:
            error_msg = str(err)
            self.root.after(0, lambda msg=error_msg: messagebox.showerror(
                "Error", f"Error en entrenamiento:\n{msg}"
            ))
        
        finally:
            self.root.after(0, self._finalizar_entrenamiento_ui)
    
    def _finalizar_entrenamiento_ui(self):
        """Restaura UI después de entrenamiento."""
        self.btn_entrenar.config(state='normal')
        self.lbl_estado_entrenamiento.config(
            text="Estado: Listo",
            foreground=self.theme['text_secondary']
        )
        self._actualizar_estado("Entrenamiento finalizado")
    
    def on_closing(self):
        """Maneja cierre de la aplicación."""
        if self.db:
            self.db.cerrar()
        self.root.destroy()


def main():
    """Punto de entrada de la aplicación."""
    # Crear ventana raíz
    root = tk.Tk()
    
    # Crear aplicación
    app = ImageClassifierApp(root)
    
    # Manejar cierre
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Iniciar loop
    print("🚀 Iniciando interfaz gráfica...")
    root.mainloop()


if __name__ == "__main__":
    main()