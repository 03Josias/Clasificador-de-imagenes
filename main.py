"""
main.py
Punto de entrada principal del Sistema de Clasificación de Imágenes con CNN.
Permite ejecutar la aplicación en diferentes modos: GUI, entrenamiento, 
evaluación o utilidades.
"""

import sys
import argparse
from pathlib import Path

# Asegurar que los módulos del proyecto sean importables
sys.path.insert(0, str(Path(__file__).parent))

from config import config, PATHS, DATASET_CONFIG, TRAINING_CONFIG, MODEL_CONFIG


def ejecutar_gui():
    """Ejecuta la interfaz gráfica de usuario."""
    print("🖥️  Iniciando modo GUI...")
    from gui.app import main as gui_main
    gui_main()


def ejecutar_entrenamiento_rapido():
    """Ejecuta entrenamiento rápido en consola."""
    print("🏋️  Iniciando entrenamiento rápido...")
    
    from data.dataset import DatasetManager
    from model.cnn import crear_modelo
    from model.trainer import crear_trainer
    
    # Verificar dataset
    dm = DatasetManager()
    ok, msg = dm.verificar_dataset()
    print(msg)
    
    if not ok:
        print("❌ Dataset no disponible. Descarga Caltech-101 primero.")
        return 1
    
    # Cargar y entrenar
    dm.cargar_dataset()
    train_loader, val_loader, test_loader = dm.crear_dataloaders()
    
    modelo = crear_modelo()
    trainer = crear_trainer(modelo, train_loader, val_loader, usar_db=True)
    
    resultados = trainer.entrenar()
    
    # Evaluar en test set
    print(f"\n🧪 Evaluando en test set...")
    modelo.eval()
    
    import torch
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(config.get_device())
            labels = labels.to(config.get_device())
            outputs = modelo(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    test_acc = correct / total
    print(f"   Test Accuracy: {test_acc:.2%}")
    
    return 0


def ejecutar_evaluacion(ruta_imagen: str):
    """Evalúa una imagen específica desde línea de comandos."""
    print(f"🔍 Evaluando: {ruta_imagen}")
    
    from PIL import Image
    import torchvision.transforms as transforms
    from model.cnn import crear_modelo
    
    # Cargar modelo
    modelo = crear_modelo()
    modelo.eval()
    
    # Cargar y preprocesar imagen
    imagen = Image.open(ruta_imagen).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize(MODEL_CONFIG.IMAGE_SIZE),
        transforms.CenterCrop(MODEL_CONFIG.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=TRAINING_CONFIG.AUGMENTATION['normalize']['mean'],
            std=TRAINING_CONFIG.AUGMENTATION['normalize']['std']
        )
    ])
    
    img_tensor = transform(imagen).unsqueeze(0).to(config.get_device())
    
    # Inferencia
    import torch.nn.functional as F
    
    with F.no_grad():
        logits = modelo(img_tensor)
        probs = F.softmax(logits, dim=1)
    
    # Top 3 predicciones
    top3_prob, top3_idx = probs.topk(3, dim=1)
    top3_prob = top3_prob.squeeze().cpu().numpy()
    top3_idx = top3_idx.squeeze().cpu().numpy()
    
    idx_to_class = DATASET_CONFIG.get_idx_to_class()
    
    print(f"\n📊 Resultados:")
    for i, (prob, idx) in enumerate(zip(top3_prob, top3_idx), 1):
        clase = idx_to_class.get(int(idx), "Desconocida")
        print(f"   {i}. {clase}: {prob:.2%}")
    
    return 0


def ejecutar_info():
    """Muestra información del sistema y configuración."""
    print(config.summary())
    
    print(f"\n📁 Estructura de directorios:")
    print(f"   Base:       {PATHS.BASE_DIR}")
    print(f"   Dataset:    {PATHS.DATASET_ROOT}")
    print(f"   Modelos:    {PATHS.MODELS_DIR}")
    print(f"   Database:   {PATHS.DB_FILE}")
    print(f"   Logs:       {PATHS.LOGS_DIR}")
    
    # Verificar componentes
    print(f"\n🔍 Verificación de componentes:")
    
    # Dataset
    from data.dataset import DatasetManager
    dm = DatasetManager()
    ok, msg = dm.verificar_dataset()
    print(f"   Dataset: {'✅' if ok else '❌'} {msg}")
    
    # Modelo
    ruta_modelo = PATHS.MODELS_DIR / "mejor_modelo.pth"
    print(f"   Modelo:  {'✅' if ruta_modelo.exists() else '❌'} {ruta_modelo.name}")
    
    # Base de datos
    try:
        from data.database import DatabaseManager
        db = DatabaseManager()
        db.cerrar()
        print(f"   Database: ✅ Conectada")
    except Exception as e:
        print(f"   Database: ❌ {e}")
    
    return 0


def ejecutar_exportar():
    """Exporta predicciones de la base de datos a CSV."""
    print("📤 Exportando datos...")
    
    try:
        from data.database import DatabaseManager
        db = DatabaseManager()
        
        ruta = db.exportar_predicciones_a_csv()
        print(f"✅ Exportado a: {ruta}")
        
        db.cerrar()
        return 0
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1


def main():
    """Función principal con parser de argumentos."""
    parser = argparse.ArgumentParser(
        description="Sistema de Clasificación de Imágenes con CNN (PyTorch)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  python main.py              # Inicia GUI (modo por defecto)
  python main.py --train      # Entrenamiento rápido en consola
  python main.py --eval img.jpg  # Evalúa imagen específica
  python main.py --info       # Muestra información del sistema
  python main.py --export     # Exporta predicciones a CSV
        """
    )
    
    parser.add_argument(
        '--train', 
        action='store_true',
        help='Ejecuta entrenamiento rápido en consola'
    )
    
    parser.add_argument(
        '--eval', 
        metavar='IMAGEN',
        help='Evalúa una imagen específica (ruta al archivo)'
    )
    
    parser.add_argument(
        '--info', 
        action='store_true',
        help='Muestra información del sistema y verifica componentes'
    )
    
    parser.add_argument(
        '--export', 
        action='store_true',
        help='Exporta predicciones de la BD a CSV'
    )
    
    parser.add_argument(
        '--gui', 
        action='store_true',
        help='Fuerza modo GUI (por defecto si no hay otros argumentos)'
    )
    
    args = parser.parse_args()
    
    # Mostrar banner
    print("""
╔══════════════════════════════════════════════════════════════════╗
║     SISTEMA DE CLASIFICACIÓN DE IMÁGENES CON CNN                 ║
║     PyTorch + Caltech-101 + SQLite + Tkinter                      ║
╚══════════════════════════════════════════════════════════════════╝
    """)
    
    # Determinar modo
    if args.train:
        return ejecutar_entrenamiento_rapido()
    elif args.eval:
        return ejecutar_evaluacion(args.eval)
    elif args.info:
        return ejecutar_info()
    elif args.export:
        return ejecutar_exportar()
    else:
        # Modo por defecto: GUI
        ejecutar_gui()
        return 0


if __name__ == "__main__":
    sys.exit(main())