
"""
data/database.py
Gestión de base de datos SQLite para el Sistema de Clasificación de Imágenes.
Maneja persistencia de predicciones, entrenamientos y métricas del modelo.
"""

import sqlite3
import json
import csv
import io
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any, Union
from contextlib import contextmanager
from dataclasses import dataclass

# Importar configuración global
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import config, DATABASE_CONFIG, PATHS


@dataclass
class Prediccion:
    """Estructura de datos para una predicción de imagen."""
    id: Optional[int] = None
    fecha: Optional[str] = None
    nombre_imagen: str = ""
    ruta_imagen: Optional[str] = None
    clase_predicha: str = ""
    confianza: float = 0.0
    tiempo_inferencia_ms: Optional[float] = None
    modelo_usado: str = "default"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convierte a diccionario para inserción en BD."""
        return {
            'nombre_imagen': self.nombre_imagen,
            'ruta_imagen': self.ruta_imagen,
            'clase_predicha': self.clase_predicha,
            'confianza': self.confianza,
            'tiempo_inferencia_ms': self.tiempo_inferencia_ms,
            'modelo_usado': self.modelo_usado
        }


@dataclass
class Entrenamiento:
    """Estructura de datos para registro de entrenamiento."""
    id: Optional[int] = None
    fecha_inicio: Optional[str] = None
    fecha_fin: Optional[str] = None
    num_epochs: int = 0
    epochs_completados: int = 0
    accuracy_final: float = 0.0
    loss_final: float = 0.0
    val_accuracy_final: float = 0.0
    val_loss_final: float = 0.0
    num_clases: int = 0
    clases: List[str] = None
    modelo_path: Optional[str] = None
    notas: Optional[str] = None
    
    def __post_init__(self):
        if self.clases is None:
            self.clases = []
    
    def to_dict(self) -> Dict[str, Any]:
        """Convierte a diccionario para inserción en BD."""
        return {
            'fecha_fin': self.fecha_fin,
            'num_epochs': self.num_epochs,
            'epochs_completados': self.epochs_completados,
            'accuracy_final': self.accuracy_final,
            'loss_final': self.loss_final,
            'val_accuracy_final': self.val_accuracy_final,
            'val_loss_final': self.val_loss_final,
            'num_clases': self.num_clases,
            'clases': json.dumps(self.clases),
            'modelo_path': self.modelo_path,
            'notas': self.notas
        }


class DatabaseManager:
    """
    Gestor principal de la base de datos SQLite.
    Implementa patrón Singleton para mantener una única conexión.
    """
    
    _instance = None
    
    def __new__(cls, *args, **kwargs):
        """Implementación Singleton para una única instancia."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, db_path: Optional[Path] = None):
        """
        Inicializa el gestor de base de datos.
        
        Args:
            db_path: Ruta al archivo SQLite. Si es None, usa configuración global.
        """
        # Evitar re-inicialización en Singleton
        if self._initialized:
            return
            
        self.db_path = db_path or PATHS.DB_FILE
        self.connection: Optional[sqlite3.Connection] = None
        self._connect()
        self._crear_tablas()
        self._crear_indices()
        self._initialized = True
        
        print(f"✅ Base de datos inicializada: {self.db_path}")
    
    def _connect(self) -> None:
        """Establece conexión con la base de datos."""
        try:
            # Crear directorio si no existe
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Conexión con detección de tipos y factory para rows
            self.connection = sqlite3.connect(
                str(self.db_path),
                detect_types=sqlite3.PARSE_DECLTYPES | sqlite3.PARSE_COLNAMES,
                check_same_thread=False  # Permitir uso en threads (GUI)
            )
            # Configurar row factory para acceso por nombre de columna
            self.connection.row_factory = sqlite3.Row
            
            # Habilitar foreign keys y optimizaciones
            self.connection.execute("PRAGMA foreign_keys = ON")
            self.connection.execute("PRAGMA journal_mode = WAL")  # Write-Ahead Logging
            self.connection.execute("PRAGMA synchronous = NORMAL")
            
        except sqlite3.Error as e:
            raise ConnectionError(f"Error al conectar a la base de datos: {e}")
    
    def _crear_tablas(self) -> None:
        """Crea las tablas necesarias si no existen."""
        try:
            cursor = self.connection.cursor()
            
            # Tabla de predicciones
            cursor.execute(DATABASE_CONFIG.SCHEMA_PREDICTIONS)
            
            # Tabla de entrenamientos
            cursor.execute(DATABASE_CONFIG.SCHEMA_TRAININGS)
            
            # Tabla de modelos guardados
            cursor.execute(DATABASE_CONFIG.SCHEMA_MODELS)
            
            self.connection.commit()
            
        except sqlite3.Error as e:
            self.connection.rollback()
            raise RuntimeError(f"Error al crear tablas: {e}")
    
    def _crear_indices(self) -> None:
        """Crea índices para optimizar consultas frecuentes."""
        indices = [
            "CREATE INDEX IF NOT EXISTS idx_predicciones_fecha ON predicciones(fecha)",
            "CREATE INDEX IF NOT EXISTS idx_predicciones_clase ON predicciones(clase_predicha)",
            "CREATE INDEX IF NOT EXISTS idx_predicciones_confianza ON predicciones(confianza)",
            "CREATE INDEX IF NOT EXISTS idx_entrenamientos_fecha ON entrenamientos(fecha_inicio)",
        ]
        
        try:
            cursor = self.connection.cursor()
            for idx_sql in indices:
                cursor.execute(idx_sql)
            self.connection.commit()
        except sqlite3.Error as e:
            print(f"⚠️  Advertencia al crear índices: {e}")
    
    @contextmanager
    def _transaccion(self):
        """
        Context manager para transacciones seguras.
        Maneja commit/rollback automáticamente.
        """
        try:
            yield self.connection.cursor()
            self.connection.commit()
        except sqlite3.Error as e:
            self.connection.rollback()
            raise RuntimeError(f"Error en transacción: {e}")
    
    # =========================================================================
    # OPERACIONES CRUD - PREDICCIONES
    # =========================================================================
    
    def insertar_prediccion(self, 
                           nombre_imagen: str,
                           clase_predicha: str,
                           confianza: float,
                           ruta_imagen: Optional[str] = None,
                           tiempo_inferencia_ms: Optional[float] = None,
                           modelo_usado: str = "default") -> int:
        """
        Inserta una nueva predicción en la base de datos.
        
        Args:
            nombre_imagen: Nombre del archivo de imagen
            clase_predicha: Clase predicha por el modelo
            confianza: Probabilidad de confianza (0-1)
            ruta_imagen: Ruta completa al archivo (opcional)
            tiempo_inferencia_ms: Tiempo de inferencia en milisegundos
            modelo_usado: Identificador del modelo utilizado
            
        Returns:
            ID del registro insertado
            
        Raises:
            ValueError: Si confianza no está en rango [0, 1]
        """
        # Validaciones
        if not 0 <= confianza <= 1:
            raise ValueError(f"Confianza debe estar entre 0 y 1, got {confianza}")
        
        if not nombre_imagen or not clase_predicha:
            raise ValueError("Nombre de imagen y clase predicha son obligatorios")
        
        try:
            with self._transaccion() as cursor:
                cursor.execute("""
                    INSERT INTO predicciones 
                    (nombre_imagen, ruta_imagen, clase_predicha, confianza, 
                     tiempo_inferencia_ms, modelo_usado)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (nombre_imagen, ruta_imagen, clase_predicha, confianza,
                      tiempo_inferencia_ms, modelo_usado))
                
                return cursor.lastrowid
                
        except sqlite3.Error as e:
            raise RuntimeError(f"Error al insertar predicción: {e}")
    
    def insertar_prediccion_obj(self, prediccion: Prediccion) -> int:
        """
        Inserta una predicción usando objeto Prediccion.
        
        Args:
            prediccion: Objeto Prediccion con los datos
            
        Returns:
            ID del registro insertado
        """
        return self.insertar_prediccion(**prediccion.to_dict())
    
    def obtener_historial(self, 
                         limite: int = 100,
                         offset: int = 0,
                         clase: Optional[str] = None,
                         orden: str = "DESC") -> List[Dict[str, Any]]:
        """
        Obtiene historial de predicciones con filtros opcionales.
        
        Args:
            limite: Número máximo de registros
            offset: Desplazamiento para paginación
            clase: Filtrar por clase específica (opcional)
            orden: "DESC" (más reciente primero) o "ASC"
            
        Returns:
            Lista de diccionarios con las predicciones
        """
        if orden not in ["ASC", "DESC"]:
            raise ValueError("Orden debe ser 'ASC' o 'DESC'")
        
        try:
            cursor = self.connection.cursor()
            
            if clase:
                query = f"""
                    SELECT * FROM predicciones 
                    WHERE clase_predicha = ?
                    ORDER BY fecha {orden}
                    LIMIT ? OFFSET ?
                """
                cursor.execute(query, (clase, limite, offset))
            else:
                query = f"""
                    SELECT * FROM predicciones 
                    ORDER BY fecha {orden}
                    LIMIT ? OFFSET ?
                """
                cursor.execute(query, (limite, offset))
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
            
        except sqlite3.Error as e:
            raise RuntimeError(f"Error al obtener historial: {e}")
    
    def obtener_prediccion_por_id(self, id: int) -> Optional[Dict[str, Any]]:
        """Obtiene una predicción específica por su ID."""
        try:
            cursor = self.connection.cursor()
            cursor.execute("SELECT * FROM predicciones WHERE id = ?", (id,))
            row = cursor.fetchone()
            return dict(row) if row else None
        except sqlite3.Error as e:
            raise RuntimeError(f"Error al obtener predicción: {e}")
    
    def eliminar_prediccion(self, id: int) -> bool:
        """Elimina una predicción por ID. Retorna True si se eliminó."""
        try:
            with self._transaccion() as cursor:
                cursor.execute("DELETE FROM predicciones WHERE id = ?", (id,))
                return cursor.rowcount > 0
        except sqlite3.Error as e:
            raise RuntimeError(f"Error al eliminar predicción: {e}")
    
    # =========================================================================
    # OPERACIONES CRUD - ENTRENAMIENTOS
    # =========================================================================
    
    def insertar_entrenamiento(self,
                              num_epochs: int,
                              epochs_completados: int,
                              accuracy_final: float,
                              loss_final: float,
                              val_accuracy_final: float = 0.0,
                              val_loss_final: float = 0.0,
                              num_clases: int = 0,
                              clases: Optional[List[str]] = None,
                              modelo_path: Optional[str] = None,
                              notas: Optional[str] = None,
                              fecha_inicio: Optional[str] = None) -> int:
        """
        Registra un nuevo entrenamiento completado.
        
        Args:
            num_epochs: Número total de epochs planificados
            epochs_completados: Epochs realmente ejecutados
            accuracy_final: Accuracy final en training
            loss_final: Loss final en training
            val_accuracy_final: Accuracy en validación
            val_loss_final: Loss en validación
            num_clases: Número de clases entrenadas
            clases: Lista de nombres de clases
            modelo_path: Ruta al archivo del modelo guardado
            notas: Comentarios adicionales
            fecha_inicio: Fecha de inicio (auto si None)
            
        Returns:
            ID del registro insertado
        """
        try:
            fecha_fin = datetime.now().isoformat()
            
            with self._transaccion() as cursor:
                cursor.execute("""
                    INSERT INTO entrenamientos 
                    (fecha_inicio, fecha_fin, num_epochs, epochs_completados,
                     accuracy_final, loss_final, val_accuracy_final, val_loss_final,
                     num_clases, clases, modelo_path, notas)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (fecha_inicio or fecha_fin, fecha_fin, num_epochs, epochs_completados,
                      accuracy_final, loss_final, val_accuracy_final, val_loss_final,
                      num_clases, json.dumps(clases or []), modelo_path, notas))
                
                return cursor.lastrowid
                
        except sqlite3.Error as e:
            raise RuntimeError(f"Error al insertar entrenamiento: {e}")
    
    def insertar_entrenamiento_obj(self, entrenamiento: Entrenamiento) -> int:
        """Inserta un entrenamiento usando objeto Entrenamiento."""
        data = entrenamiento.to_dict()
        data['fecha_inicio'] = entrenamiento.fecha_inicio
        return self.insertar_entrenamiento(**data)
    
    def obtener_entrenamientos(self, limite: int = 10) -> List[Dict[str, Any]]:
        """Obtiene historial de entrenamientos recientes."""
        try:
            cursor = self.connection.cursor()
            cursor.execute("""
                SELECT * FROM entrenamientos 
                ORDER BY fecha_inicio DESC
                LIMIT ?
            """, (limite,))
            
            rows = cursor.fetchall()
            resultados = []
            for row in rows:
                row_dict = dict(row)
                # Deserializar clases JSON
                try:
                    row_dict['clases'] = json.loads(row_dict['clases'] or '[]')
                except json.JSONDecodeError:
                    row_dict['clases'] = []
                resultados.append(row_dict)
            
            return resultados
            
        except sqlite3.Error as e:
            raise RuntimeError(f"Error al obtener entrenamientos: {e}")
    
    # =========================================================================
    # ANÁLISIS Y ESTADÍSTICAS
    # =========================================================================
    
    def obtener_estadisticas_por_clase(self) -> List[Dict[str, Any]]:
        """
        Obtiene estadísticas agregadas por clase predicha.
        
        Returns:
            Lista con conteos, confianza promedio, min/max por clase
        """
        try:
            cursor = self.connection.cursor()
            cursor.execute("""
                SELECT 
                    clase_predicha,
                    COUNT(*) as total_predicciones,
                    AVG(confianza) as confianza_promedio,
                    MIN(confianza) as confianza_minima,
                    MAX(confianza) as confianza_maxima,
                    MAX(fecha) as ultima_prediccion
                FROM predicciones
                GROUP BY clase_predicha
                ORDER BY total_predicciones DESC
            """)
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
            
        except sqlite3.Error as e:
            raise RuntimeError(f"Error al obtener estadísticas: {e}")
    
    def obtener_distribucion_temporal(self, 
                                     dias: int = 30) -> List[Dict[str, Any]]:
        """
        Obtiene distribución de predicciones en el tiempo.
        
        Args:
            dias: Número de días hacia atrás para analizar
            
        Returns:
            Predicciones agrupadas por día
        """
        try:
            cursor = self.connection.cursor()
            cursor.execute("""
                SELECT 
                    DATE(fecha) as dia,
                    COUNT(*) as total,
                    AVG(confianza) as confianza_promedio
                FROM predicciones
                WHERE fecha >= DATE('now', '-{} days')
                GROUP BY DATE(fecha)
                ORDER BY dia
            """.format(dias))
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
            
        except sqlite3.Error as e:
            raise RuntimeError(f"Error al obtener distribución temporal: {e}")
    
    def obtener_metricas_resumen(self) -> Dict[str, Any]:
        """
        Obtiene métricas generales del sistema.
        
        Returns:
            Diccionario con totales, promedios y métricas clave
        """
        try:
            cursor = self.connection.cursor()
            
            # Total predicciones
            cursor.execute("SELECT COUNT(*) FROM predicciones")
            total_predicciones = cursor.fetchone()[0]
            
            # Total entrenamientos
            cursor.execute("SELECT COUNT(*) FROM entrenamientos")
            total_entrenamientos = cursor.fetchone()[0]
            
            # Confianza promedio global
            cursor.execute("SELECT AVG(confianza) FROM predicciones")
            confianza_promedio = cursor.fetchone()[0] or 0.0
            
            # Clase más frecuente
            cursor.execute("""
                SELECT clase_predicha, COUNT(*) as count
                FROM predicciones
                GROUP BY clase_predicha
                ORDER BY count DESC
                LIMIT 1
            """)
            row = cursor.fetchone()
            clase_mas_frecuente = row[0] if row else None
            
            # Última predicción
            cursor.execute("""
                SELECT fecha, clase_predicha, confianza
                FROM predicciones
                ORDER BY fecha DESC
                LIMIT 1
            """)
            row = cursor.fetchone()
            ultima_prediccion = dict(row) if row else None
            
            return {
                'total_predicciones': total_predicciones,
                'total_entrenamientos': total_entrenamientos,
                'confianza_promedio_global': round(confianza_promedio, 4),
                'clase_mas_frecuente': clase_mas_frecuente,
                'ultima_prediccion': ultima_prediccion,
                'timestamp': datetime.now().isoformat()
            }
            
        except sqlite3.Error as e:
            raise RuntimeError(f"Error al obtener métricas: {e}")
    
    # =========================================================================
    # EXPORTACIÓN Y UTILIDADES
    # =========================================================================
    
    def exportar_predicciones_a_csv(self, 
                                   ruta_salida: Optional[Path] = None) -> str:
        """
        Exporta todas las predicciones a archivo CSV.
        
        Args:
            ruta_salida: Ruta del archivo CSV. Si es None, genera automático.
            
        Returns:
            Ruta del archivo CSV generado
        """
        if ruta_salida is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            ruta_salida = PATHS.LOGS_DIR / f"predicciones_export_{timestamp}.csv"
        
        try:
            cursor = self.connection.cursor()
            cursor.execute("SELECT * FROM predicciones ORDER BY fecha DESC")
            rows = cursor.fetchall()
            
            # Obtener nombres de columnas
            columnas = [description[0] for description in cursor.description]
            
            with open(ruta_salida, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(columnas)
                writer.writerows(rows)
            
            print(f"✅ Exportado: {ruta_salida} ({len(rows)} registros)")
            return str(ruta_salida)
            
        except Exception as e:
            raise RuntimeError(f"Error al exportar a CSV: {e}")
    
    def buscar_predicciones(self,
                           texto: Optional[str] = None,
                           clase: Optional[str] = None,
                           confianza_min: Optional[float] = None,
                           confianza_max: Optional[float] = None,
                           fecha_desde: Optional[str] = None,
                           fecha_hasta: Optional[str] = None,
                           limite: int = 100) -> List[Dict[str, Any]]:
        """
        Búsqueda avanzada de predicciones con múltiples filtros.
        
        Args:
            texto: Buscar en nombre_imagen (LIKE)
            clase: Filtrar por clase exacta
            confianza_min: Confianza mínima inclusive
            confianza_max: Confianza máxima inclusive
            fecha_desde: Fecha inicial (ISO format)
            fecha_hasta: Fecha final (ISO format)
            limite: Máximo resultados
            
        Returns:
            Lista de predicciones que coinciden
        """
        try:
            condiciones = []
            parametros = []
            
            if texto:
                condiciones.append("nombre_imagen LIKE ?")
                parametros.append(f"%{texto}%")
            
            if clase:
                condiciones.append("clase_predicha = ?")
                parametros.append(clase)
            
            if confianza_min is not None:
                condiciones.append("confianza >= ?")
                parametros.append(confianza_min)
            
            if confianza_max is not None:
                condiciones.append("confianza <= ?")
                parametros.append(confianza_max)
            
            if fecha_desde:
                condiciones.append("fecha >= ?")
                parametros.append(fecha_desde)
            
            if fecha_hasta:
                condiciones.append("fecha <= ?")
                parametros.append(fecha_hasta)
            
            where_clause = " AND ".join(condiciones) if condiciones else "1=1"
            
            query = f"""
                SELECT * FROM predicciones
                WHERE {where_clause}
                ORDER BY fecha DESC
                LIMIT ?
            """
            parametros.append(limite)
            
            cursor = self.connection.cursor()
            cursor.execute(query, tuple(parametros))
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
            
        except sqlite3.Error as e:
            raise RuntimeError(f"Error en búsqueda: {e}")
    
    def limpiar_historial_antiguo(self, dias: int = 90) -> int:
        """
        Elimina predicciones antiguas para mantener la BD ligera.
        
        Args:
            dias: Eliminar registros más antiguos que N días
            
        Returns:
            Número de registros eliminados
        """
        if dias <= 0:
            return 0
        
        try:
            with self._transaccion() as cursor:
                cursor.execute("""
                    DELETE FROM predicciones
                    WHERE fecha < DATE('now', '-{} days')
                """.format(dias))
                
                eliminados = cursor.rowcount
                print(f"🗑️  Limpiadas {eliminados} predicciones antiguas (>{dias} días)")
                return eliminados
                
        except sqlite3.Error as e:
            raise RuntimeError(f"Error al limpiar historial: {e}")
    
    # =========================================================================
    # MANTENIMIENTO Y CIERRE
    # =========================================================================
    
    def ejecutar_mantenimiento(self) -> Dict[str, Any]:
        """
        Ejecuta tareas de mantenimiento de la base de datos.
        
        Returns:
            Estadísticas del mantenimiento realizado
        """
        try:
            cursor = self.connection.cursor()
            
            # VACUUM para optimizar espacio
            cursor.execute("VACUUM")
            
            # ANALYZE para optimizar queries
            cursor.execute("ANALYZE")
            
            # Estadísticas
            cursor.execute("SELECT COUNT(*) FROM predicciones")
            total_predicciones = cursor.fetchone()[0]
            
            cursor.execute("SELECT page_count * page_size as size FROM pragma_page_count(), pragma_page_size()")
            size_bytes = cursor.fetchone()[0]
            
            return {
                'total_predicciones': total_predicciones,
                'tamano_mb': round(size_bytes / (1024 * 1024), 2),
                'mantenimiento': 'OK',
                'timestamp': datetime.now().isoformat()
            }
            
        except sqlite3.Error as e:
            raise RuntimeError(f"Error en mantenimiento: {e}")
    
    def cerrar(self) -> None:
        """Cierra la conexión de forma segura."""
        if self.connection:
            try:
                self.connection.commit()
                self.connection.close()
                self.connection = None
                DatabaseManager._instance = None
                print("✅ Conexión a base de datos cerrada")
            except sqlite3.Error as e:
                print(f"⚠️  Error al cerrar conexión: {e}")
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit con limpieza automática."""
        self.cerrar()
        return False
    
    def __del__(self):
        """Destructor para cerrar conexión si no se hizo explícitamente."""
        if hasattr(self, 'connection') and self.connection:
            self.cerrar()


# =============================================================================
# FUNCIONES DE UTILIDAD Y TEST
# =============================================================================

def inicializar_base_datos() -> DatabaseManager:
    """
    Función helper para inicializar la base de datos desde otros módulos.
    
    Returns:
        Instancia de DatabaseManager lista para usar
    """
    return DatabaseManager()


def test_database():
    """Función de prueba para verificar funcionamiento de la base de datos."""
    print("\n" + "="*60)
    print("TEST DE BASE DE DATOS")
    print("="*60)
    
    # Inicializar
    db = DatabaseManager()
    
    # Test inserción predicción
    print("\n1. Insertando predicciones de prueba...")
    id1 = db.insertar_prediccion("test1.jpg", "guitar", 0.95, tiempo_inferencia_ms=45.2)
    id2 = db.insertar_prediccion("test2.jpg", "camera", 0.87, tiempo_inferencia_ms=38.5)
    id3 = db.insertar_prediccion("test3.jpg", "guitar", 0.92, tiempo_inferencia_ms=41.0)
    print(f"   Insertados IDs: {id1}, {id2}, {id3}")
    
    # Test historial
    print("\n2. Obteniendo historial...")
    historial = db.obtener_historial(limite=5)
    for h in historial:
        print(f"   {h['fecha']}: {h['clase_predicha']} ({h['confianza']:.2%})")
    
    # Test estadísticas por clase
    print("\n3. Estadísticas por clase:")
    stats = db.obtener_estadisticas_por_clase()
    for s in stats:
        print(f"   {s['clase_predicha']}: {s['total_predicciones']} pred, "
              f"confianza avg: {s['confianza_promedio']:.2%}")
    
    # Test entrenamiento
    print("\n4. Insertando registro de entrenamiento...")
    id_train = db.insertar_entrenamiento(
        num_epochs=50,
        epochs_completados=35,
        accuracy_final=0.89,
        loss_final=0.34,
        val_accuracy_final=0.85,
        val_loss_final=0.41,
        num_clases=10,
        clases=["accordion", "camera", "guitar"],
        notas="Entrenamiento de prueba con early stopping"
    )
    print(f"   Entrenamiento ID: {id_train}")
    
    # Test métricas resumen
    print("\n5. Métricas generales:")
    resumen = db.obtener_metricas_resumen()
    for key, value in resumen.items():
        print(f"   {key}: {value}")
    
    # Test exportación CSV
    print("\n6. Exportando a CSV...")
    ruta_csv = db.exportar_predicciones_a_csv()
    
    # Cerrar
    db.cerrar()
    print("\n✅ Test completado exitosamente")
    print("="*60)


if __name__ == "__main__":
    test_database()