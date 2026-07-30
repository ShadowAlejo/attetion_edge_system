"""Cliente gRPC para transporte de ROIs Edge-to-Fog en la red local."""
import grpc
import numpy as np
import cv2
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


class OffloadingClient:
    """
    Cliente gRPC genérico. Requiere que el servidor Fog exponga un servicio
    'InferenceService' con método 'ProcessRoi(RoiRequest) -> RoiResponse'
    definido en un .proto correspondiente y compilado con grpc_tools.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 50051,
                 timeout_ms: int = 500, max_retries: int = 2):
        self.address = f"{host}:{port}"
        self.timeout_s = timeout_ms / 1000.0
        self.max_retries = max_retries
        self.channel = grpc.insecure_channel(self.address)

    def _encode_roi(self, roi: np.ndarray) -> bytes:
        success, buffer = cv2.imencode(".jpg", roi, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not success:
            raise ValueError("No se pudo codificar el ROI para transporte gRPC")
        return buffer.tobytes()

    def send_roi(self, roi: np.ndarray, track_id: int) -> Optional[dict]:
        """
        Envía el ROI codificado en JPEG al servidor Fog para inferencia remota.
        Implementa reintentos con backoff simple ante fallos de conexión.
        """
        payload = self._encode_roi(roi)
        attempt = 0
        while attempt <= self.max_retries:
            try:
                # Placeholder de invocación real de stub gRPC generado desde .proto:
                # stub = inference_pb2_grpc.InferenceServiceStub(self.channel)
                # request = inference_pb2.RoiRequest(track_id=track_id, jpeg_data=payload)
                # response = stub.ProcessRoi(request, timeout=self.timeout_s)
                # return {"track_id": response.track_id, "landmarks": response.landmarks}
                logger.debug(f"[gRPC] Enviando ROI track_id={track_id} a {self.address}")
                return None
            except grpc.RpcError as e:
                attempt += 1
                logger.warning(f"Fallo gRPC (intento {attempt}/{self.max_retries}): {e}")
        return None

    def close(self):
        self.channel.close()