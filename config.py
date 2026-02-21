"""
config.py
Configuración global del Sistema de Clasificación de Imágenes con PyTorch.
Centraliza parámetros, rutas e hiperparámetros para facilitar la experimentación.
"""

import os
import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


# =============================================================================
# CONFIGURACIÓN DE RUTAS DEL SISTEMA
# =============================================================================

@dataclass
class PathConfig:
    """
    Gestiona todas las rutas del proyecto de forma multiplataforma.
    """
    # Ruta base del proyecto (directorio padre de config.py)
    BASE_DIR: Path = field(default_factory=lambda: Path(__file__).parent.absolute())
    
    # Directorios principales
    DATA_DIR: Path = field(init=False)      # Datos y dataset
    MODELS_DIR: Path = field(init=False)    # Modelos entrenados (.pth)
    DB_DIR: Path = field(init=False)        # Base de datos SQLite
    LOGS_DIR: Path = field(init=False)      # Logs y métricas
    
    # Archivos específicos
    DATASET_ROOT: Path = field(init=False)  # Raíz de Caltech-101
    DB_FILE: Path = field(init=False)       # Archivo SQLite
    
    def __post_init__(self):
        """Inicializa rutas derivadas automáticamente."""
        # CAMBIO AQUÍ: Apuntar a dataset/caltech101
        self.DATA_DIR = self.BASE_DIR / "dataset" / "caltech101"
    
        self.MODELS_DIR = self.BASE_DIR / "models"
        self.DB_DIR = self.BASE_DIR / "database"
        self.LOGS_DIR = self.BASE_DIR / "logs"
    
        self.DATASET_ROOT = self.DATA_DIR  # Ahora apunta a la subcarpeta caltech101
        self.DB_FILE = self.DB_DIR / "predictions.db"
    
        # Crear directorios si no existen
        for directory in [self.MODELS_DIR, self.DB_DIR, self.LOGS_DIR]:
            directory.mkdir(parents=True, exist_ok=True)
    
    def validate_dataset(self) -> bool:
        """
        Verifica si el dataset existe en la ruta especificada.
        Retorna True si existe, False en caso contrario.
        """
        return self.DATASET_ROOT.exists() and self.DATASET_ROOT.is_dir()
    
    def get_model_path(self, filename: str = "modelo_final.pth") -> Path:
        """Retorna ruta completa para guardar/cargar modelos."""
        return self.MODELS_DIR / filename


# =============================================================================
# CONFIGURACIÓN DEL DATASET
# =============================================================================

@dataclass
class DatasetConfig:
    """
    Configuración específica del dataset Caltech-101.
    Define clases seleccionadas y particiones train/val/test.
    """
    # Selección de 10 clases variadas para iniciar el proyecto
    # Fácilmente extensible a 20 o más clases
    SELECTED_CLASSES: List[str] = field(default_factory=lambda: [
        "chair",          # Mueble
        "cat",            # Animal
        "butterfly",      # Insecto/Naturaleza
        "watch",          # Accesorio
        "elephant",       # Animal
        "guitar",         # Instrumento musical
    ])
    
    # Extensiones de imagen soportadas
    SUPPORTED_EXTENSIONS: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
    
    # Proporciones de división del dataset
    TRAIN_SPLIT: float = 0.80
    VAL_SPLIT: float = 0.1
    TEST_SPLIT: float = 0.1  # Calculado automáticamente como resto
    
    # Semilla para reproducibilidad de splits aleatorios
    RANDOM_SEED: int = 42
    
    def __post_init__(self):
        """Validaciones de configuración del dataset."""
        assert abs(self.TRAIN_SPLIT + self.VAL_SPLIT + self.TEST_SPLIT - 1.0) < 1e-6, \
            "Las proporciones de split deben sumar 1.0"
        
        assert len(self.SELECTED_CLASSES) >= 2, \
            "Se requieren al menos 2 clases para clasificación"
    
    @property
    def num_classes(self) -> int:
        """Retorna número de clases seleccionadas."""
        return len(self.SELECTED_CLASSES)
    
    def get_class_to_idx(self) -> dict:
        """
        Genera mapeo clase -> índice numérico.
        Útil para convertir predicciones numéricas a nombres de clase.
        """
        return {cls_name: idx for idx, cls_name in enumerate(sorted(self.SELECTED_CLASSES))}
    
    def get_idx_to_class(self) -> dict:
        """Genera mapeo índice numérico -> nombre de clase."""
        return {idx: cls_name for cls_name, idx in self.get_class_to_idx().items()}


# =============================================================================
# CONFIGURACIÓN DEL MODELO (CNN)
# =============================================================================

@dataclass
class ModelConfig:
    """
    Arquitectura e hiperparámetros de la Red Neuronal Convolucional.
    Diseñada para imágenes 128x128 de Caltech-101.
    """
    # Dimensiones de entrada
    IMAGE_SIZE: Tuple[int, int] = (128, 128)  # (alto, ancho)
    INPUT_CHANNELS: int = 3                    # RGB
    
    # Arquitectura de la CNN (profundidad de filtros por bloque)
    CONV_FILTERS: List[int] = field(default_factory=lambda: [32, 64, 128])
    KERNEL_SIZE: int = 3                       # Tamaño de kernel convolucional
    STRIDE: int = 1
    PADDING: int = 1
    
    # Capas fully connected
    FC_HIDDEN_SIZE: int = 256                  # Neuronas en capa oculta FC
    DROPOUT_RATE: float = 0.5                  # Regularización dropout
    
    # Normalización y activación
    USE_BATCH_NORM: bool = True
    ACTIVATION: str = "relu"                   # relu, leaky_relu, elu
    
    @property
    def input_shape(self) -> Tuple[int, int, int]:
        """Retorna forma de entrada (C, H, W) para PyTorch."""
        return (self.INPUT_CHANNELS, self.IMAGE_SIZE[0], self.IMAGE_SIZE[1])


# =============================================================================
# CONFIGURACIÓN DE ENTRENAMIENTO
# =============================================================================

@dataclass
class TrainingConfig:
    """
    Hiperparámetros y estrategias de entrenamiento.
    Incluye early stopping, schedulers y data augmentation.
    """
    # Hiperparámetros básicos
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 0.001               # 0.001
    NUM_EPOCHS: int = 50                       # Máximo epochs (early stopping limita)
    WEIGHT_DECAY: float =0.0001                # Regularización L2
    
    # Optimizador
    OPTIMIZER: str = "adam"                    # adam, sgd, adamw
    
    # Scheduler (reducción de learning rate)
    USE_SCHEDULER: bool = True
    SCHEDULER_TYPE: str = "step"               # step, plateau, cosine
    SCHEDULER_STEP_SIZE: int = 10              # Reducir LR cada N epochs
    SCHEDULER_GAMMA: float = 0.1               # Factor de reducción (LR *= 0.1)
    
    # Early Stopping (evitar overfitting)
    USE_EARLY_STOPPING: bool = True
    PATIENCE: int = 5                          # Epochs sin mejora antes de detener
    MIN_DELTA: float = 0.001                   # Mejora mínima considerada significativa
    
    # Data Augmentation (entrenamiento)
    AUGMENTATION: dict = field(default_factory=lambda: {
        "rotation": 15,           # Grados de rotación aleatoria
        "horizontal_flip": True,  # Volteo horizontal
        "color_jitter": {         # Variación de color
            "brightness": 0.2,
            "contrast": 0.2,
            "saturation": 0.2
        },
        "random_crop": True,      # Crop aleatorio con padding
        "normalize": {            # Normalización ImageNet-style
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225]
        }
    })
    
    # Validación y test (sin augmentación, solo normalize)
    VAL_TEST_TRANSFORM: dict = field(default_factory=lambda: {
        "normalize": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225]
        }
    })
    
    # Dispositivo de cómputo
    DEVICE: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    
    def __post_init__(self):
        """Validaciones y ajustes post-inicialización."""
        # Ajustar batch size si no hay GPU (CPU es más lenta)
        if self.DEVICE == "cpu" and self.BATCH_SIZE > 32:
            print(f"⚠️  Aviso: Usando CPU. Reduciendo batch_size de {self.BATCH_SIZE} a 16")
            self.BATCH_SIZE = 16
        
        print(f"🖥️  Dispositivo seleccionado: {self.DEVICE}")
        
        # Validar configuración
        assert self.PATIENCE < self.NUM_EPOCHS, \
            "PATIENCE debe ser menor que NUM_EPOCHS"


# =============================================================================
# CONFIGURACIÓN DE LA BASE DE DATOS
# =============================================================================

@dataclass
class DatabaseConfig:
    """
    Esquema y configuración de la base de datos SQLite.
    Define tablas para predicciones y entrenamientos.
    """
    # Nombres de tablas
    TABLE_PREDICTIONS: str = "predicciones"
    TABLE_TRAININGS: str = "entrenamientos"
    TABLE_MODELS: str = "modelos_guardados"
    
    # Esquema SQL para creación de tablas
    SCHEMA_PREDICTIONS: str = """
        CREATE TABLE IF NOT EXISTS predicciones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fecha TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            nombre_imagen TEXT NOT NULL,
            ruta_imagen TEXT,
            clase_predicha TEXT NOT NULL,
            confianza REAL NOT NULL,
            tiempo_inferencia_ms REAL,
            modelo_usado TEXT DEFAULT 'default'
        )
    """
    
    SCHEMA_TRAININGS: str = """
        CREATE TABLE IF NOT EXISTS entrenamientos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fecha_inicio TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            fecha_fin TIMESTAMP,
            num_epochs INTEGER,
            epochs_completados INTEGER,
            accuracy_final REAL,
            loss_final REAL,
            val_accuracy_final REAL,
            val_loss_final REAL,
            num_clases INTEGER,
            clases TEXT,  -- JSON array de clases
            modelo_path TEXT,
            notas TEXT
        )
    """
    
    SCHEMA_MODELS: str = """
        CREATE TABLE IF NOT EXISTS modelos_guardados (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fecha TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            nombre_archivo TEXT NOT NULL,
            ruta_completa TEXT NOT NULL,
            accuracy REAL,
            num_clases INTEGER,
            clases TEXT,
            notas TEXT
        )
    """
    
    # Límites y configuraciones
    MAX_HISTORY_PREDICTIONS: int = 10000  # Límite para consultas recientes
    AUTO_CLEANUP_DAYS: int = 90           # Borrar predicciones antiguas (0 = nunca)


# =============================================================================
# CONFIGURACIÓN DE LA INTERFAZ GRÁFICA (GUI)
# =============================================================================

@dataclass
class GUIConfig:
    """
    Configuración visual y de comportamiento de la interfaz Tkinter.
    """
    # Dimensiones de ventana
    WINDOW_WIDTH: int = 1200
    WINDOW_HEIGHT: int = 800
    MIN_WIDTH: int = 800
    MIN_HEIGHT: int = 600
    
    # Tamaño de visualización de imágenes
    PREVIEW_MAX_SIZE: Tuple[int, int] = (400, 400)  # Máximo en preview
    
    # Colores y estilo
    THEME: dict = field(default_factory=lambda: {
        "primary": "#2196F3",      # Azul Material
        "secondary": "#FF9800",    # Naranja
        "success": "#4CAF50",      # Verde
        "danger": "#f44336",       # Rojo
        "background": "#f5f5f5",   # Gris claro
        "surface": "#ffffff",      # Blanco
        "text": "#212121",         # Negro suave
        "text_secondary": "#757575" # Gris texto
    })
    
    # Fuentes
    FONT_FAMILY: str = "Segoe UI"  # Windows moderno, fallback a Arial
    FONT_SIZES: dict = field(default_factory=lambda: {
        "title": 24,
        "header": 18,
        "normal": 12,
        "small": 10
    })
    
    # Comportamiento
    AUTO_SAVE_PREDICTIONS: bool = True
    SHOW_CONFIDENCE_THRESHOLD: float = 0.5  # Resaltar si confianza < 50%


# =============================================================================
# CONFIGURACIÓN GLOBAL UNIFICADA
# =============================================================================

class Config:
    """
    Clase principal que agrupa todas las configuraciones del sistema.
    Uso: from config import config
    """
    def __init__(self):
        self.paths = PathConfig()
        self.dataset = DatasetConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.database = DatabaseConfig()
        self.gui = GUIConfig()
        
        # Validación cruzada de configuraciones
        self._validate()
    
    def _validate(self):
        """Valida consistencia entre diferentes módulos de configuración."""
        # Verificar que num_classes coincida con la arquitectura esperada
        assert self.dataset.num_classes > 1, \
            "El dataset debe tener al menos 2 clases"
        
        # Verificar que IMAGE_SIZE sea consistente
        assert all(s >= 32 for s in self.model.IMAGE_SIZE), \
            "Las imágenes deben ser al menos 32x32 píxeles"
        
        print(f"✅ Configuración cargada exitosamente")
        print(f"   📊 Clases: {self.dataset.num_classes}")
        print(f"   🖼️  Tamaño imagen: {self.model.IMAGE_SIZE}")
        print(f"   🗄️  Base de datos: {self.paths.DB_FILE}")
    
    def get_device(self) -> torch.device:
        """Retorna dispositivo torch configurado."""
        return torch.device(self.training.DEVICE)
    
    def summary(self) -> str:
        """Retorna resumen legible de la configuración actual."""
        return f"""
                   CONFIGURACIÓN DEL SISTEMA                      
          Dataset: {self.dataset.num_classes:2d} clases seleccionadas              
          Imagen:  {self.model.IMAGE_SIZE[0]}x{self.model.IMAGE_SIZE[1]} píxeles, {self.model.INPUT_CHANNELS} canales          ║
          Modelo:  CNN con {self.model.CONV_FILTERS} filtros              
          Entrenamiento: {self.training.NUM_EPOCHS} epochs max, batch={self.training.BATCH_SIZE:2d}   
          Dispositivo: {self.training.DEVICE:10s}                            
          Database: {self.paths.DB_FILE.name:20s}                    
        """


# =============================================================================
# INSTANCIA GLOBAL (Singleton)
# =============================================================================

# Crear instancia única para importar en todo el proyecto
config = Config()

# Permitir acceso directo a sub-configuraciones frecuentes
# Ejemplo: from config import DATASET_CONFIG en lugar de config.dataset
PATHS = config.paths
DATASET_CONFIG = config.dataset
MODEL_CONFIG = config.model
TRAINING_CONFIG = config.training
DATABASE_CONFIG = config.database
GUI_CONFIG = config.gui


if __name__ == "__main__":
    # Test de configuración
    print(config.summary())
    
    print("\n📁 Estructura de rutas:")
    print(f"   Base: {PATHS.BASE_DIR}")
    print(f"   Dataset: {PATHS.DATASET_ROOT} (existe: {PATHS.validate_dataset()})")
    print(f"   Modelos: {PATHS.MODELS_DIR}")
    print(f"   DB: {PATHS.DB_FILE}")
    
    print(f"\n🏷️  Mapeo de clases:")
    for idx, cls in DATASET_CONFIG.get_idx_to_class().items():
        print(f"   {idx}: {cls}")