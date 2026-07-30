import cv2
import numpy as np
import os
import argparse
import time

def calibrate_chessboard(rows, cols, square_size, out_path="data/calibration/camera_matrix.npy"):
    """
    Calibra la cámara usando un tablero de ajedrez mostrado frente a la webcam.
    """
    # Criterios de terminación para la calibración subpixel
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # Preparar puntos 3D (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square_size

    # Arrays para almacenar puntos de objetos (3D) y puntos de imagen (2D)
    objpoints = []
    imgpoints = []

    cap = cv2.VideoCapture(0)
    print(f"Buscando tablero de {cols}x{rows}...")
    print("Presiona 'c' cuando el tablero esté siendo detectado (líneas dibujadas) para capturar.")
    print("Captura unas 15-20 imágenes desde diferentes ángulos.")
    print("Presiona 'q' para salir y calcular la calibración.\n")

    captured_count = 0
    img_shape = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if img_shape is None:
            img_shape = frame.shape[:2][::-1] # (W, H)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Encontrar esquinas del tablero
        ret_corners, corners = cv2.findChessboardCorners(gray, (cols, rows), None)

        display_frame = frame.copy()
        
        if ret_corners:
            # Refinar las coordenadas de las esquinas
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            # Dibujar esquinas
            cv2.drawChessboardCorners(display_frame, (cols, rows), corners2, ret_corners)

        cv2.putText(display_frame, f"Capturadas: {captured_count} (Mínimo recomendado: 15)", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow('Calibracion (Presiona c para capturar, q para salir)', display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('c') and ret_corners:
            objpoints.append(objp)
            imgpoints.append(corners2)
            captured_count += 1
            print(f"Captura {captured_count} guardada.")
            time.sleep(0.5) # Pausa para evitar capturas múltiples iguales
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if captured_count < 5:
        print("Error: No hay suficientes capturas (mínimo 5) para calibrar la cámara.")
        return

    print("\nCalculando matriz de cámara... esto puede tomar un momento.")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)

    if ret:
        print(f"\nCalibración exitosa. Error RMS: {ret:.4f}")
        print("Matriz Intrínseca (camera_matrix):\n", mtx)
        print("Coeficientes de Distorsión:\n", dist)

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        np.save(out_path, mtx)
        
        # Opcional: También guardar coeficientes de distorsión
        dist_path = out_path.replace("camera_matrix", "dist_coeffs")
        np.save(dist_path, dist)
        
        print(f"\nMatriz guardada en {out_path}")
        print(f"Coeficientes de distorsión guardados en {dist_path}")
    else:
        print("Falló el cálculo de calibración.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrar cámara usando tablero de ajedrez.")
    parser.add_argument("--rows", type=int, default=6, help="Número de intersecciones interiores (filas)")
    parser.add_argument("--cols", type=int, default=9, help="Número de intersecciones interiores (columnas)")
    parser.add_argument("--size", type=float, default=25.0, help="Tamaño de los cuadrados en mm (default 25.0)")
    parser.add_argument("--out", type=str, default="data/calibration/camera_matrix.npy", help="Ruta de salida")
    args = parser.parse_args()
    
    calibrate_chessboard(args.rows, args.cols, args.size, args.out)
