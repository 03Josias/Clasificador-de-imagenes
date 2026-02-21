"""
model/trainer.py
Motor de entrenamiento para la CNN de Caltech-101.
Gestiona loops de train/val, optimización, early stopping y métricas.
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau
from torch.utils.data import DataLoader

# Importar configuración y módulos del proyecto
sys.path.append(str(Path(__file__).parent.parent))
from config import (
    config, 
    TRAINING_CONFIG, 
    DATASET_CONFIG, 
    PATHS
)
from data.database import DatabaseManager, Entrenamiento


class EarlyStopping:
    """
    Implementación de Early Stopping para evitar overfitting.
    Detiene el entrenamiento si la métrica de validación no mejora
    después de un número de epochs (paciencia).
    """
    
    def __init__(self, 
                 patience: int = 7, 
                 min_delta: float = 1e-4,
                 mode: str = 'min'):
        """
        Args:
            patience: Número de epochs sin mejora antes de detener
            min_delta: Mejora mínima considerada significativa
            mode: 'min' para loss, 'max' para accuracy
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
        
        # Determinar si buscamos mínimo o máximo
        self.is_better = lambda score, best: score < best - min_delta if mode == 'min' else score > best + min_delta
    
    def __call__(self, score: float, epoch: int) -> bool:
        """
        Evalúa si debe detenerse el entrenamiento.
        
        Args:
            score: Métrica actual (loss o accuracy)
            epoch: Número de epoch actual
            
        Returns:
            True si debe detenerse, False en caso contrario
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        
        if self.is_better(score, self.best_score):
            # Mejora encontrada
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return False
        else:
            # No mejora
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
            return False
    
    def reset(self):
        """Reinicia el estado del early stopping."""
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0


class ModelTrainer:
    """
    Gestor completo del ciclo de entrenamiento de la CNN.
    """
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 device: Optional[torch.device] = None,
                 db_manager: Optional[DatabaseManager] = None):
        """
        Inicializa el trainer con modelo y dataloaders.
        
        Args:
            model: Instancia de CNNCaltech101
            train_loader: DataLoader de entrenamiento
            val_loader: DataLoader de validación
            device: Dispositivo de cómputo (auto si None)
            db_manager: Instancia de DatabaseManager para logging (opcional)
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device or config.get_device()
        self.db = db_manager
        
        # Mover modelo a dispositivo
        self.model.to(self.device)
        
        # Configuración de entrenamiento
        self.num_epochs = TRAINING_CONFIG.NUM_EPOCHS
        self.learning_rate = TRAINING_CONFIG.LEARNING_RATE
        self.weight_decay = TRAINING_CONFIG.WEIGHT_DECAY
        
        # Historial de métricas
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rates': [],
            'epoch_times': []
        }
        
        # Mejor modelo
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.best_model_path = None
        
        # Configurar componentes de entrenamiento
        self._setup_loss_function()
        self._setup_optimizer()
        self._setup_scheduler()
        self._setup_early_stopping()
        
        print(f"\n🏋️  ModelTrainer inicializado")
        print(f"   Epochs: {self.num_epochs}")
        print(f"   LR inicial: {self.learning_rate}")
        print(f"   Early stopping: {'Sí' if TRAINING_CONFIG.USE_EARLY_STOPPING else 'No'}")
        print(f"   Patience: {TRAINING_CONFIG.PATIENCE}")
    
    def _setup_loss_function(self) -> None:
        """Configura función de pérdida."""
        self.criterion = nn.CrossEntropyLoss()
        print(f"   Loss function: CrossEntropyLoss")
    
    def _setup_optimizer(self) -> None:
        """Configura optimizador según configuración."""
        optimizer_name = TRAINING_CONFIG.OPTIMIZER.lower()
        
        if optimizer_name == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        elif optimizer_name == 'adamw':
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay
            )
        elif optimizer_name == 'sgd':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.learning_rate,
                momentum=TRAINING_CONFIG.MOMENTUM,
                weight_decay=self.weight_decay
            )
        else:
            raise ValueError(f"Optimizador no soportado: {optimizer_name}")
        
        print(f"   Optimizador: {optimizer_name.upper()}")
    
    def _setup_scheduler(self) -> None:
        """Configura learning rate scheduler."""
        if not TRAINING_CONFIG.USE_SCHEDULER:
            self.scheduler = None
            print(f"   Scheduler: Ninguno")
            return
        
        scheduler_type = TRAINING_CONFIG.SCHEDULER_TYPE.lower()
        
        if scheduler_type == 'step':
            self.scheduler = StepLR(
                self.optimizer,
                step_size=TRAINING_CONFIG.SCHEDULER_STEP_SIZE,
                gamma=TRAINING_CONFIG.SCHEDULER_GAMMA
            )
            print(f"   Scheduler: StepLR (step={TRAINING_CONFIG.SCHEDULER_STEP_SIZE}, gamma={TRAINING_CONFIG.SCHEDULER_GAMMA})")
        elif scheduler_type == 'plateau':
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=TRAINING_CONFIG.SCHEDULER_GAMMA,
                patience=3,
                verbose=True
            )
            print(f"   Scheduler: ReduceLROnPlateau")
        else:
            self.scheduler = None
            print(f"   Scheduler: Ninguno (tipo no reconocido)")
    
    def _setup_early_stopping(self) -> None:
        """Configura early stopping."""
        if TRAINING_CONFIG.USE_EARLY_STOPPING:
            self.early_stopping = EarlyStopping(
                patience=TRAINING_CONFIG.PATIENCE,
                min_delta=TRAINING_CONFIG.MIN_DELTA,
                mode='min'  # Monitoreamos val_loss
            )
        else:
            self.early_stopping = None
    
    def _train_epoch(self, epoch: int) -> Tuple[float, float]:
        """
        Ejecuta una época de entrenamiento.
        
        Args:
            epoch: Número de época actual
            
        Returns:
            (loss_promedio, accuracy)
        """
        self.model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        start_time = time.time()
        
        for batch_idx, (images, labels) in enumerate(self.train_loader):
            # Mover datos a dispositivo
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Estadísticas
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct_predictions += (predicted == labels).sum().item()
            total_samples += labels.size(0)
            
            # Print progreso cada 10 batches (opcional, para datasets grandes)
            if (batch_idx + 1) % 10 == 0:
                print(f"      Batch [{batch_idx+1}/{len(self.train_loader)}] Loss: {loss.item():.4f}")
        
        epoch_time = time.time() - start_time
        
        # Calcular métricas de la época
        epoch_loss = running_loss / total_samples
        epoch_acc = correct_predictions / total_samples
        
        return epoch_loss, epoch_acc, epoch_time
    
    def _validate_epoch(self) -> Tuple[float, float]:
        """
        Ejecuta validación en el conjunto de validación.
        
        Returns:
            (val_loss, val_accuracy)
        """
        self.model.eval()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Estadísticas
                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                correct_predictions += (predicted == labels).sum().item()
                total_samples += labels.size(0)
        
        # Calcular métricas
        val_loss = running_loss / total_samples
        val_acc = correct_predictions / total_samples
        
        return val_loss, val_acc
    
    def entrenar(self) -> Dict[str, Any]:
        """
        Ejecuta el ciclo completo de entrenamiento.
        
        Returns:
            Diccionario con historial y métricas finales
        """
        print(f"\n{'='*70}")
        print(f"INICIANDO ENTRENAMIENTO")
        print(f"{'='*70}")
        
        fecha_inicio = datetime.now().isoformat()
        epochs_completados = 0
        
        for epoch in range(1, self.num_epochs + 1):
            print(f"\n📅 Epoch [{epoch}/{self.num_epochs}]")
            print("-" * 70)
            
            # Entrenamiento
            train_loss, train_acc, epoch_time = self._train_epoch(epoch)
            
            # Validación
            val_loss, val_acc = self._validate_epoch()
            
            # Guardar métricas
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['epoch_times'].append(epoch_time)
            
            # Learning rate actual
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rates'].append(current_lr)
            
            # Scheduler step
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Mostrar métricas
            print(f"   ⏱️  Tiempo: {epoch_time:.2f}s")
            print(f"   📉 Train Loss: {train_loss:.4f} | Acc: {train_acc:.2%}")
            print(f"   📊 Val Loss:   {val_loss:.4f} | Acc: {val_acc:.2%}")
            print(f"   🔧 LR: {current_lr:.6f}")
            
            # Guardar mejor modelo
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.guardar_mejor_modelo(epoch, val_acc)
                print(f"   💾 ¡Nuevo mejor modelo! Val Acc: {val_acc:.2%}")
            
            epochs_completados = epoch
            
            # Early stopping check
            if self.early_stopping is not None:
                should_stop = self.early_stopping(val_loss, epoch)
                if should_stop:
                    print(f"\n⏹️  Early stopping activado en epoch {epoch}")
                    print(f"   Mejor epoch: {self.early_stopping.best_epoch} (val_loss: {self.early_stopping.best_score:.4f})")
                    break
        
        # Finalizar entrenamiento
        fecha_fin = datetime.now().isoformat()
        
        # Guardar en base de datos si está disponible
        if self.db is not None:
            self._registrar_en_bd(
                fecha_inicio, fecha_fin, epochs_completados,
                train_loss, train_acc, val_loss, val_acc
            )
        
        # Resumen final
        self._imprimir_resumen(fecha_inicio, fecha_fin, epochs_completados)
        
        return self._compilar_resultados(epochs_completados)
    
    def guardar_mejor_modelo(self, epoch: int, val_acc: float) -> str:
        """
        Guarda el mejor modelo basado en validación.
        
        Args:
            epoch: Número de época
            val_acc: Accuracy de validación
            
        Returns:
            Ruta del modelo guardado
        """
        metadata = {
            'epoch': epoch,
            'val_accuracy': val_acc,
            'train_accuracy': self.history['train_acc'][-1] if self.history['train_acc'] else 0,
            'val_loss': self.history['val_loss'][-1] if self.history['val_loss'] else 0,
            'train_loss': self.history['train_loss'][-1] if self.history['train_loss'] else 0,
        }
        
        self.best_model_path = self.model.guardar(
            ruta=PATHS.MODELS_DIR / "mejor_modelo.pth",
            metadata=metadata
        )
        
        return self.best_model_path
    
    def _registrar_en_bd(self, 
                        fecha_inicio: str, 
                        fecha_fin: str, 
                        epochs_completados: int,
                        train_loss: float,
                        train_acc: float,
                        val_loss: float,
                        val_acc: float) -> None:
        """
        Registra el entrenamiento en la base de datos.
        """
        try:
            entrenamiento = Entrenamiento(
                fecha_inicio=fecha_inicio,
                fecha_fin=fecha_fin,
                num_epochs=self.num_epochs,
                epochs_completados=epochs_completados,
                accuracy_final=train_acc,
                loss_final=train_loss,
                val_accuracy_final=val_acc,
                val_loss_final=val_loss,
                num_clases=DATASET_CONFIG.num_classes,
                clases=DATASET_CONFIG.SELECTED_CLASSES.copy(),
                modelo_path=self.best_model_path,
                notas=f"Early stopping: {self.early_stopping.early_stop if self.early_stopping else False}"
            )
            
            self.db.insertar_entrenamiento_obj(entrenamiento)
            print(f"   🗄️  Entrenamiento registrado en BD")
            
        except Exception as e:
            print(f"   ⚠️  Error al registrar en BD: {e}")
    
    def _imprimir_resumen(self, 
                         fecha_inicio: str, 
                         fecha_fin: str, 
                         epochs_completados: int) -> None:
        """Imprime resumen final del entrenamiento."""
        print(f"\n{'='*70}")
        print("RESUMEN FINAL DEL ENTRENAMIENTO")
        print(f"{'='*70}")
        print(f"Inicio:     {fecha_inicio}")
        print(f"Fin:        {fecha_fin}")
        print(f"Epochs:     {epochs_completados}/{self.num_epochs}")
        print(f"Mejor época: {self.best_epoch} (Val Acc: {self.best_val_acc:.2%})")
        print(f"Mejor modelo: {self.best_model_path}")
        print(f"\nMétricas finales:")
        print(f"   Train Loss: {self.history['train_loss'][-1]:.4f}")
        print(f"   Train Acc:  {self.history['train_acc'][-1]:.2%}")
        print(f"   Val Loss:   {self.history['val_loss'][-1]:.4f}")
        print(f"   Val Acc:    {self.history['val_acc'][-1]:.2%}")
        print(f"{'='*70}")
    
    def _compilar_resultados(self, epochs_completados: int) -> Dict[str, Any]:
        """
        Compila todos los resultados del entrenamiento.
        
        Returns:
            Diccionario completo con historial y métricas
        """
        return {
            'history': self.history,
            'best_epoch': self.best_epoch,
            'best_val_acc': self.best_val_acc,
            'best_model_path': self.best_model_path,
            'total_epochs': epochs_completados,
            'num_epochs_planned': self.num_epochs,
            'early_stopped': self.early_stopping.early_stop if self.early_stopping else False,
            'config': {
                'learning_rate': self.learning_rate,
                'batch_size': TRAINING_CONFIG.BATCH_SIZE,
                'optimizer': TRAINING_CONFIG.OPTIMIZER,
                'scheduler': TRAINING_CONFIG.SCHEDULER_TYPE if TRAINING_CONFIG.USE_SCHEDULER else None
            }
        }
    
    def obtener_curvas_entrenamiento(self) -> Dict[str, List[float]]:
        """
        Retorna datos para graficar curvas de entrenamiento.
        
        Returns:
            Diccionario con listas de métricas por epoch
        """
        return {
            'epochs': list(range(1, len(self.history['train_loss']) + 1)),
            'train_loss': self.history['train_loss'],
            'train_acc': self.history['train_acc'],
            'val_loss': self.history['val_loss'],
            'val_acc': self.history['val_acc'],
            'learning_rates': self.history['learning_rates']
        }


def crear_trainer(modelo: nn.Module,
                  train_loader: DataLoader,
                  val_loader: DataLoader,
                  usar_db: bool = False) -> ModelTrainer:
    """
    Factory function para crear trainer con configuración global.
    
    Args:
        modelo: Modelo a entrenar
        train_loader: DataLoader de entrenamiento
        val_loader: DataLoader de validación
        usar_db: Si True, inicializa conexión a base de datos
        
    Returns:
        Instancia de ModelTrainer lista para usar
    """
    db = DatabaseManager() if usar_db else None
    return ModelTrainer(modelo, train_loader, val_loader, db_manager=db)


# =============================================================================
# TEST DEL TRAINER
# =============================================================================

def test_trainer():
    """Test básico del trainer con datos dummy."""
    print("\n" + "="*70)
    print("TEST DE MODEL TRAINER")
    print("="*70)
    
    # Importar modelo y crear dummy data
    from cnn import crear_modelo
    
    # Crear modelo pequeño para test rápido
    modelo = crear_modelo()
    
    # Crear datos dummy (simulando DataLoaders)
    batch_size = 4
    num_batches = 3
    
    class DummyDataset(torch.utils.data.Dataset):
        def __len__(self):
            return batch_size * num_batches
        
        def __getitem__(self, idx):
            # Imagen 3x128x128, label 0-9
            img = torch.randn(3, 128, 128)
            label = idx % 10
            return img, label
    
    dummy_data = DummyDataset()
    train_loader = torch.utils.data.DataLoader(dummy_data, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(dummy_data, batch_size=batch_size, shuffle=False)
    
    # Crear trainer (sin DB para test rápido)
    trainer = crear_trainer(modelo, train_loader, val_loader, usar_db=False)
    
    # Reducir epochs para test
    trainer.num_epochs = 2
    
    print(f"\n🧪 Iniciando test con {trainer.num_epochs} epochs...")
    
    # Entrenar
    resultados = trainer.entrenar()
    
    print(f"\n✅ Test completado")
    print(f"   Epochs ejecutados: {resultados['total_epochs']}")
    print(f"   Historial train_loss: {resultados['history']['train_loss']}")
    print(f"   Historial val_acc: {resultados['history']['val_acc']}")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    test_trainer()
