"""
model/cnn.py
Arquitectura CNN para clasificación de imágenes Caltech-101.
Define modelo convolucional con bloques modulares y cálculo automático de dimensiones.
"""

import math
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from datetime import datetime  # CORREGIDO: importar datetime estándar

import torch
import torch.nn as nn
import torch.nn.functional as F

# Importar configuración
sys.path.append(str(Path(__file__).parent.parent))
from config import config, MODEL_CONFIG, DATASET_CONFIG, TRAINING_CONFIG, PATHS


class ConvBlock(nn.Module):
    """
    Bloque convolucional reutilizable: Conv + BN + Activation + Pool.
    """
    
    def __init__(self, 
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int = 3,
                 stride: int = 1,
                 padding: int = 1,
                 use_batch_norm: bool = True,
                 activation: str = 'relu',
                 pool_size: int = 2):
        super(ConvBlock, self).__init__()
        
        # Capa convolucional
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=not use_batch_norm  # Sin bias si usamos BN
        )
        
        # Batch Normalization
        self.bn = nn.BatchNorm2d(out_channels) if use_batch_norm else nn.Identity()
        
        # Activación
        if activation == 'relu':
            self.activation = nn.ReLU(inplace=True)
        elif activation == 'leaky_relu':
            self.activation = nn.LeakyReLU(0.1, inplace=True)
        elif activation == 'elu':
            self.activation = nn.ELU(inplace=True)
        else:
            self.activation = nn.ReLU(inplace=True)
        
        # Pooling
        self.pool = nn.MaxPool2d(kernel_size=pool_size, stride=pool_size)
        
        # Inicialización He/Kaiming
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Inicialización He para convergencia más rápida."""
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        if self.conv.bias is not None:
            nn.init.constant_(self.conv.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        x = self.pool(x)
        return x


class CNNCaltech101(nn.Module):
    """
    CNN completa para clasificación de imágenes Caltech-101.
    Arquitectura configurable con cálculo automático de dimensiones.
    """
    
    def __init__(self,
                 input_channels: int = 3,
                 image_size: Tuple[int, int] = (128, 128),
                 conv_filters: List[int] = None,
                 fc_hidden_size: int = 256,
                 num_classes: int = 10,
                 dropout_rate: float = 0.5,
                 use_batch_norm: bool = True,
                 activation: str = 'relu'):
        """
        Inicializa la CNN.
        
        Args:
            input_channels: Canales de entrada (3 para RGB)
            image_size: (alto, ancho) de imagen de entrada
            conv_filters: Lista de filtros por bloque convolucional
            fc_hidden_size: Neuronas en capa oculta FC
            num_classes: Número de clases de salida
            dropout_rate: Tasa de dropout para regularización
            use_batch_norm: Usar BatchNorm
            activation: Función de activación ('relu', 'leaky_relu', 'elu')
        """
        super(CNNCaltech101, self).__init__()
        
        # Configuración
        self.input_channels = input_channels
        self.image_size = image_size
        self.conv_filters = conv_filters or MODEL_CONFIG.CONV_FILTERS
        self.fc_hidden_size = fc_hidden_size
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # Construir bloques convolucionales
        self.conv_blocks = nn.ModuleList()
        in_ch = input_channels
        
        for out_ch in self.conv_filters:
            block = ConvBlock(
                in_channels=in_ch,
                out_channels=out_ch,
                kernel_size=MODEL_CONFIG.KERNEL_SIZE,
                stride=MODEL_CONFIG.STRIDE,
                padding=MODEL_CONFIG.PADDING,
                use_batch_norm=use_batch_norm,
                activation=activation,
                pool_size=2
            )
            self.conv_blocks.append(block)
            in_ch = out_ch
        
        # Calcular tamaño de salida de convoluciones para FC
        self.feature_size = self._calculate_feature_size()
        flattened_size = self.conv_filters[-1] * self.feature_size * self.feature_size
        
        print(f"📐 Tamaño después de convoluciones: {flattened_size} ({self.conv_filters[-1]} x {self.feature_size} x {self.feature_size})")
        
        # Capas Fully Connected
        self.fc_layers = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(flattened_size, fc_hidden_size),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(fc_hidden_size, num_classes)
        )
        
        # Inicialización Xavier para capas FC
        self._initialize_fc_weights()
        
        # Conteo de parámetros
        self._print_model_summary()
    
    def _calculate_feature_size(self) -> int:
        """
        Calcula el tamaño espacial de salida después de todas las convoluciones.
        Asume que cada ConvBlock reduce a la mitad con MaxPool(2).
        """
        h, w = self.image_size
        # Cada bloque con MaxPool2d(2) reduce a la mitad
        for _ in self.conv_blocks:
            h = h // 2
            w = w // 2
        # Asume cuadrado
        return h
    
    def _initialize_fc_weights(self):
        """Inicialización Xavier para capas fully connected."""
        for m in self.fc_layers.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def _print_model_summary(self):
        """Imprime resumen del modelo."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(f"\n🏗️  CNN Caltech-101")
        print(f"   Entrada: {self.input_channels}x{self.image_size[0]}x{self.image_size[1]}")
        print(f"   Bloques conv: {self.conv_filters}")
        print(f"   FC: {self.fc_hidden_size} → {self.num_classes}")
        print(f"   Parámetros: {total_params:,} total, {trainable_params:,} entrenables")
        print(f"   Dropout: {self.dropout_rate}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass del modelo.
        
        Args:
            x: Tensor de entrada [batch, channels, height, width]
            
        Returns:
            Logits [batch, num_classes]
        """
        # Atravesar bloques convolucionales
        for block in self.conv_blocks:
            x = block(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Capas FC
        x = self.fc_layers(x)
        
        return x
    
    def get_predictions(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Obtiene predicciones con probabilidades.
        
        Args:
            x: Tensor de entrada
            
        Returns:
            (clases_predichas, probabilidades)
        """
        logits = self.forward(x)
        probabilities = F.softmax(logits, dim=1)
        predicted_classes = torch.argmax(probabilities, dim=1)
        return predicted_classes, probabilities
    
    def guardar(self, 
               ruta: Optional[Path] = None,
               metadata: Optional[Dict] = None) -> str:
        """
        Guarda el modelo en disco.
        
        Args:
            ruta: Ruta de guardado. Si None, usa nombre por defecto.
            metadata: Diccionario con info adicional (accuracy, epoch, etc.)
            
        Returns:
            Ruta del archivo guardado
        """
        if ruta is None:
            # CORREGIDO: usar datetime estándar, no torch.datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            ruta = PATHS.MODELS_DIR / f"modelo_cnn_{timestamp}.pth"
        
        ruta = Path(ruta)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'model_config': {
                'input_channels': self.input_channels,
                'image_size': self.image_size,
                'conv_filters': self.conv_filters,
                'fc_hidden_size': self.fc_hidden_size,
                'num_classes': self.num_classes,
                'dropout_rate': self.dropout_rate,
            },
            'metadata': metadata or {},
            'timestamp': datetime.now().isoformat()  # CORREGIDO aquí también
        }
        
        torch.save(checkpoint, ruta)
        print(f"💾 Modelo guardado: {ruta}")
        return str(ruta)
    
    def cargar(self, ruta: Path) -> None:
        """
        Carga pesos del modelo desde archivo.
        
        Args:
            ruta: Ruta al archivo .pth
        """
        ruta = Path(ruta)
        if not ruta.exists():
            raise FileNotFoundError(f"No existe el modelo: {ruta}")
        
        checkpoint = torch.load(ruta, map_location='cpu')
        self.load_state_dict(checkpoint['model_state_dict'])
        print(f"📂 Modelo cargado: {ruta}")
        
        if 'metadata' in checkpoint and checkpoint['metadata']:
            print(f"   Metadata: {checkpoint['metadata']}")


def crear_modelo(device: Optional[torch.device] = None) -> CNNCaltech101:
    """
    Factory function para crear modelo con configuración global.
    
    Args:
        device: Dispositivo ('cuda' o 'cpu'). Si None, usa config.
        
    Returns:
        Modelo inicializado y movido al dispositivo
    """
    if device is None:
        device = config.get_device()
    
    model = CNNCaltech101(
        input_channels=MODEL_CONFIG.INPUT_CHANNELS,
        image_size=MODEL_CONFIG.IMAGE_SIZE,
        conv_filters=MODEL_CONFIG.CONV_FILTERS,
        fc_hidden_size=MODEL_CONFIG.FC_HIDDEN_SIZE,
        num_classes=DATASET_CONFIG.num_classes,
        dropout_rate=MODEL_CONFIG.DROPOUT_RATE,
        use_batch_norm=MODEL_CONFIG.USE_BATCH_NORM,
        activation=MODEL_CONFIG.ACTIVATION
    )
    
    model = model.to(device)
    print(f"   Dispositivo: {device}")
    
    return model


def test_modelo():
    """Test de creación y forward pass del modelo."""
    print("\n" + "="*60)
    print("TEST DE MODELO CNN")
    print("="*60)
    
    # Crear modelo
    device = config.get_device()
    print(f"\n🖥️  Dispositivo: {device}")
    
    model = crear_modelo(device)
    
    # Test forward pass con batch dummy
    batch_size = 4
    dummy_input = torch.randn(
        batch_size, 
        MODEL_CONFIG.INPUT_CHANNELS,
        MODEL_CONFIG.IMAGE_SIZE[0],
        MODEL_CONFIG.IMAGE_SIZE[1]
    ).to(device)
    
    print(f"\n🧪 Test forward pass:")
    print(f"   Input shape: {dummy_input.shape}")
    
    # Forward
    model.eval()
    with torch.no_grad():
        logits = model(dummy_input)
        clases, probs = model.get_predictions(dummy_input)
    
    print(f"   Output shape: {logits.shape}")
    print(f"   Clases predichas: {clases.tolist()}")
    print(f"   Max probabilidades: {probs.max(dim=1)[0].tolist()}")
    
    # Test guardar/cargar
    print(f"\n💾 Test guardar/cargar:")
    ruta = model.guardar(metadata={'test': True, 'accuracy': 0.0})
    
    # Crear nuevo modelo y cargar
    model2 = crear_modelo(device)
    model2.cargar(ruta)
    
    # Verificar que produce mismos resultados
    with torch.no_grad():
        logits2 = model2(dummy_input)
    
    print(f"   Diferencia logits: {(logits - logits2).abs().max().item():.2e}")
    
    print("\n✅ Test completado exitosamente")
    print("="*60)


if __name__ == "__main__":
    test_modelo()