import argparse
import numpy as np
import os
import math

def generate_synthetic_matrix(width, height, fov_deg=60.0, out_path="data/calibration/camera_matrix.npy"):
    """
    Genera una matriz intrínseca de cámara asumiendo un modelo pinhole sin distorsión,
    basada en la resolución y el campo de visión (FOV).
    """
    # El centro óptico asume el centro exacto de la imagen
    cx = width / 2.0
    cy = height / 2.0
    
    # Calcular distancia focal basada en el Field of View diagonal / horizontal aproximado
    # f = (W / 2) / tan(FOV / 2)
    f = (width / 2.0) / math.tan(math.radians(fov_deg / 2.0))
    
    camera_matrix = np.array([
        [f, 0.0, cx],
        [0.0, f, cy],
        [0.0, 0.0, 1.0]
    ], dtype=np.float64)
    
    # Crear directorio base si no existe, asumiendo ejecución desde la raíz del proyecto
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    
    # Guardar en binario
    np.save(out_path, camera_matrix)
    print(f"Matriz sintética generada exitosamente en {out_path}")
    print("Matriz:\n", camera_matrix)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generar matriz de cámara sintética.")
    parser.add_argument("--width", type=int, required=True, help="Ancho de resolución (ej. 1280)")
    parser.add_argument("--height", type=int, required=True, help="Alto de resolución (ej. 720)")
    parser.add_argument("--fov", type=float, default=60.0, help="Campo de visión en grados (default 60)")
    parser.add_argument("--out", type=str, default="data/calibration/camera_matrix.npy", help="Ruta de salida")
    args = parser.parse_args()
    
    generate_synthetic_matrix(args.width, args.height, args.fov, args.out)
