# Attention Edge System - Monitor de Atención en Tiempo Real

Este proyecto implementa un sistema avanzado de visión artificial diseñado para medir el nivel de atención de los usuarios en tiempo real. Utiliza procesamiento "en el borde" (Edge Computing) y un orquestador que balancea la carga visual dinámicamente.

## 🏗 Arquitectura del Sistema

El sistema sigue una arquitectura modular en pipeline:
- **`src/core`**: Modelos base de detección y filtrado (YOLO, YuNet, Tracking).
- **`src/metrics`**: Módulos matemáticos y geométricos para calcular la atención (Head Pose, Gaze, EAR).
- **`src/edge_balancer`**: Sistema de orquestación de carga que decide si procesar frames localmente o descartarlos/delegarlos según la complejidad visual.
- **`src/gui`**: Interfaz de usuario construida con PyQt5 para visualización en tiempo real.
- **`src/system_monitor`**: Recolector de métricas de hardware (CPU, RAM).

## 🧠 Modelos Usados

1. **YOLO11n (You Only Look Once - Nano):**
   - **Función:** Detección primaria de personas. Escanea todo el frame para encontrar cajas delimitadoras (Bounding Boxes) de humanos.
   - **Formato:** Exportado a formato ONNX (`yolo11n.onnx`) para inferencia optimizada sin PyTorch.
2. **YuNet:**
   - **Función:** Detección facial de alta velocidad. Trabaja solo dentro del recorte (ROI) extraído por YOLO para ubicar 5 puntos clave faciales (landmarks: 2 ojos, nariz, 2 comisuras de la boca).
   - **Formato:** Modelo ONNX del OpenCV Zoo (`face_detection_yunet.onnx`).

## 🛠 Ayudas para el Tracking y Algoritmos Adicionales

Para garantizar la continuidad y estabilidad cuando los modelos fallan por oclusiones o parpadeos:
- **Filtro de Kalman (`face_tracker.py`):** Predice la posición de la cara y de los puntos clave si YuNet no logra detectar el rostro en un frame. Otorga continuidad fluida y elimina el "parpadeo" de detecciones.
- **ByteTrack / SORT (Lógica de Rastreo en YOLO):** Mantiene un ID único por persona en pantalla, evitando mezclar cálculos entre distintos usuarios.
- **Suavizado Temporal (Filtro EMA en `temporal_smoother.py`):** Suaviza los ángulos de la cabeza (Pitch, Yaw) para evitar saltos bruscos en el porcentaje de atención.
- **Debouncer de Alertas:** Evita que parpadeos naturales o movimientos de 1 segundo dispararen alertas de baja atención. Requiere que la distracción se mantenga durante varios frames (persistencia temporal).

## 📊 Métricas para el Cálculo de Porcentaje de Atención

El modelo de atención (`attention_index.py`) es un compuesto ponderado de tres factores principales:

1. **Pose de la Cabeza (Pitch & Yaw) [Peso: 40%]:**
   - Utiliza el algoritmo `solvePnP` (Perspective-n-Point) para proyectar los 5 puntos 2D de YuNet sobre un modelo estándar 3D de una cabeza.
   - Calcula cuánto se desvía la cabeza del centro del monitor (Tolerancia relajada a 45° en Guiñada y 40° en Cabeceo).
2. **Vector de Mirada (Gaze) [Peso: 40%]:**
   - Derivado de la matriz de rotación de la pose. Calcula un vector direccional y verifica si cruza un "cono focal de atención" de 15 grados hacia la pantalla.
3. **Fatiga Visual (EAR - Eye Aspect Ratio) [Peso: 20%]:**
   - (Actualmente relajado por limitaciones de modelos de 5 puntos). Evalúa proporciones geométricas para identificar somnolencia u ojos cerrados prolongados.

**Nota sobre Confianza:** El sistema transfiere dinámicamente el peso matemático. Si el ajuste de la pose tiene alto error de reproyección (porque la cara está muy cerca de la cámara o parcialmente ocluida), le quita peso a la Pose y se lo transfiere a otras métricas para no penalizar injustamente.

## 🔧 Correcciones Aplicadas (Modelos e Iluminación)

1. **Correcciones de Modelos Geométricos:**
   - **Error de 5 Puntos (PnP):** OpenCV 5.0 bloquea el algoritmo `SOLVEPNP_ITERATIVE` con 5 puntos. Se cambió a `SOLVEPNP_SQPNP` para garantizar el procesamiento de los puntos de YuNet sin excepciones internas.
   - **Inversión de Ejes 3D:** Se corrigió el modelo espacial en `model_config.yaml` invirtiendo los signos de `Y` y `Z` para que coincidieran con la cámara de OpenCV (Y hacia abajo, Z hacia adelante), evitando falsos Pitch de 180°.
   - **Tolerancia a Escala:** Se aumentó el límite estricto de error de reproyección (de 25px a 150px) para no abortar cálculos cuando la cara del usuario está muy cerca a la webcam.
2. **Correcciones para Iluminación (Anti-Reflejos):**
   - Se desactivó el ecualizador de histograma adaptativo (CLAHE) en el pipeline de YuNet, ya que potenciaba artificialmente los reflejos de luz en los lentes de los usuarios, "cegando" a la red neuronal.
   - Se relajó el umbral de confianza mínimo a `0.4` para que el sistema no descarte rostros parcialmente borrosos por movimiento o reflejos.
3. **Filtro Anti-Sombras (`shadow_filter.py`):**
   - Evalúa varianza de textura, densidad de bordes (Canny) y brillo del fondo para descartar falsas detecciones de YOLO que a menudo confunden sombras en la pared con personas.

## 📈 Dashboard de Análisis en Tiempo Real (HTML)

Se ha incorporado un panel de control interactivo en formato web (`dashboard/index.html`) que permite monitorear el estado interno y el rendimiento de la pipeline de IA en tiempo real. 

**Características del Dashboard:**
- **Estética Premium:** Desarrollado con HTML, CSS vainilla (Glassmorphism, Dark Mode) y JavaScript nativo. Usa la tipografía `Outfit` para una lectura cómoda.
- **Gráficos Fluidos:** Utiliza `Chart.js` para renderizar el historial de FPS, la latencia detallada en milisegundos de cada módulo (YOLO, YuNet, Kalman, PnP), y el historial de fatiga (EAR).
- **Conexión Automática (WebSockets):** El backend en Python levanta un servidor asíncrono con la librería `websockets` en un hilo (QThread) independiente que no bloquea la interfaz de PyQt6. El programa genera un archivo dinámico `config.js` para comunicar la IP/Puerto (leídos desde `system_config.yaml`) al HTML sin lidiar con los bloqueos del sistema de archivos de Windows.
- **Acceso Remoto:** Si se configura el `host` con la IP de la red local (ej. `192.168.100.61`) en `system_config.yaml`, el dashboard puede visualizarse en cualquier dispositivo móvil o tablet de la misma red Wi-Fi, mostrando los datos de atención que captura la PC.

El navegador web se abrirá automáticamente apuntando a este panel en cuanto inicies `main.py`.

## 🚀 Cómo Ejecutar el Sistema


1. **Requisitos Previos:**
   - Python 3.10 o superior.
   - Entorno virtual activado.

2. **Instalación de Dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ejecución del Monitor:**
   ```bash
   python main.py
   ```
   *Se abrirá la ventana principal (GUI) y encenderá la webcam por defecto.*

## 💻 Comandos Adicionales Usados en el Desarrollo

Para exportar el modelo YOLO a un formato ligero y descargar YuNet, se utilizaron los siguientes comandos (Powershell):

```powershell
# Instalar paquete YOLO
pip install ultralytics

# Descargar y exportar YOLO11n a ONNX (Inferencia por CPU más rápida)
python -c "from ultralytics import YOLO; m = YOLO('yolo11n.pt'); m.export(format='onnx')"
move yolo11n.onnx data\models\yolo11n.onnx

# Descargar modelo YuNet pre-entrenado
curl.exe -L -o data\models\face_detection_yunet.onnx https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
```