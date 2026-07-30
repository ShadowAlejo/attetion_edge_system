"""Orquestador principal que integra core, metrics y edge_balancer."""
import time
import numpy as np
from src.core.preprocessor import Preprocessor
from src.core.yolo_detector import YoloDetector
from src.core.tracker import ByteTracker
from src.core.roi_extractor import RoiExtractor
from src.core.yunet_detector import YuNetDetector
from src.core.shadow_filter import ShadowFilter
from src.core.face_tracker import FaceTracker
from src.metrics.head_pose import HeadPoseEstimator
from src.metrics.ear_calculator import EarCalculator
from src.metrics.gaze_tracker import GazeTracker
from src.metrics.attention_index import AttentionIndexModel
from src.metrics.temporal_smoother import ExponentialSmoother, AlertDebouncer
from src.edge_balancer.visual_complexity import VisualComplexityCalculator
from src.edge_balancer.load_dispatcher import LoadDispatcher, ProcessingDestination
from src.gui.components.widgets.video_widget import VideoWidget


class AttentionPipeline:
    def __init__(self, system_config: dict, model_config: dict):
        hw = system_config["hardware"]
        eb = system_config["edge_balancer"]

        # ------------------------------------------------------------------
        # Núcleo de detección / tracking de personas
        # ------------------------------------------------------------------
        self.preprocessor = Preprocessor(target_size=tuple(model_config["yolo"]["input_size"]))
        self.yolo = YoloDetector(
            weights_path=model_config["yolo"]["weights_path"],
            input_size=tuple(model_config["yolo"]["input_size"]),
            conf_threshold=model_config["yolo"]["conf_threshold"],
            iou_threshold=model_config["yolo"]["iou_threshold"],
            target_class_id=model_config["yolo"]["target_class_id"],
            use_gpu=hw["use_gpu"]
        )
        self.tracker = ByteTracker(
            min_stride=eb["min_stride_k"], max_stride=eb["max_stride_k"],
            base_stride=eb["base_stride_k"]
        )

        # Filtro de falsos positivos tipo sombra (geometría + textura + bordes)
        self.shadow_filter = ShadowFilter(
            min_aspect_ratio=0.5, max_aspect_ratio=5.0,
            min_score=1
        )

        # ------------------------------------------------------------------
        # Detección y tracking de rostro
        # ------------------------------------------------------------------
        self.roi_extractor = RoiExtractor()
        self.yunet = YuNetDetector(
            weights_path=model_config["yunet"]["weights_path"],
            input_size=tuple(model_config["yunet"]["input_size"]),
            conf_threshold=model_config["yunet"]["conf_threshold"],
            enable_multiscale=True,
            enable_enhancement=False
        )
        # Tracker Kalman por landmark, da continuidad si YuNet falla un frame
        self.face_tracker = FaceTracker(max_misses=30)

        # ------------------------------------------------------------------
        # Métricas de atención
        # ------------------------------------------------------------------
        self.head_pose = HeadPoseEstimator(
            camera_matrix_path=model_config["pnp"]["camera_matrix_path"],
            model_points_3d=model_config["pnp"]["model_points_3d"]
        )
        self.ear_calc = EarCalculator(
            ear_threshold=model_config["thresholds"]["ear_blink"],
            drowsy_frames=model_config["thresholds"]["ear_drowsy_frames"]
        )
        self.gaze_tracker = GazeTracker(gaze_cone_deg=model_config["thresholds"]["gaze_cone_deg"])
        self.attention_model = AttentionIndexModel(
            alert_threshold=model_config["thresholds"]["attention_index_alert"],
            yaw_limit_deg=model_config["thresholds"]["yaw_attention_deg"],
            pitch_limit_deg=model_config["thresholds"]["pitch_attention_deg"]
        )

        # Umbrales guardados como atributos para uso directo en el loop
        self.yaw_limit = model_config["thresholds"]["yaw_attention_deg"]
        self.pitch_limit = model_config["thresholds"]["pitch_attention_deg"]
        self.drowsy_frames_limit = model_config["thresholds"]["ear_drowsy_frames"]

        # Suavizado temporal (EMA) y debounce de alertas
        self.smoother = ExponentialSmoother(alpha=0.3)
        self.debouncer = AlertDebouncer(consecutive_frames=5)

        # ------------------------------------------------------------------
        # Balanceo de carga Edge/Fog
        # ------------------------------------------------------------------
        self.complexity_calc = VisualComplexityCalculator()
        self.dispatcher = LoadDispatcher(
            queue_max_size=eb["queue_max_size"],
            backpressure_watermark=eb["backpressure_watermark"],
            complexity_threshold_offload=eb["complexity_threshold_offload"],
            complexity_threshold_local=eb["complexity_threshold_local"]
        )

        self._last_time = time.time()

    # ----------------------------------------------------------------------
    def _cleanup_stale_tracks(self, active_ids: set):
        """Libera estado de suavizado/debounce/face-tracker de IDs que ya no existen."""
        stale_ids = set(self.smoother._state.keys()) - active_ids
        for sid in stale_ids:
            self.smoother.reset_track(sid)
            self.debouncer.reset_track(sid)
            self.face_tracker.reset_track(sid)

    # ----------------------------------------------------------------------
    def process_frame(self, frame: np.ndarray):
        now = time.time()
        fps = 1.0 / max(now - self._last_time, 1e-6)
        self._last_time = now

        # --- Detección de personas (YOLO) ---
        letterboxed, scale, pad = self.preprocessor.process(frame)
        detections = self.yolo.infer(letterboxed)

        bboxes_orig = []
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            ox1 = int((x1 - pad[0]) / scale)
            oy1 = int((y1 - pad[1]) / scale)
            ox2 = int((x2 - pad[0]) / scale)
            oy2 = int((y2 - pad[1]) / scale)
            bboxes_orig.append((ox1, oy1, ox2, oy2))

        # --- Filtro anti-sombras: descarta bboxes que no parecen personas reales ---
        bboxes_orig = self.shadow_filter.filter_detections(frame, bboxes_orig)

        # --- Tracking de personas (Kalman + ByteTrack) ---
        tracks = self.tracker.update(bboxes_orig)
        complexity = self.complexity_calc.compute(frame, bboxes_orig)

        # --- Limpieza de estado de tracks que ya no existen ---
        active_ids = {t.track_id for t in tracks}
        self._cleanup_stale_tracks(active_ids)

        faces, events = [], []
        stride_ks = []

        for track in tracks:
            stride_ks.append(track.stride_k)
            run_yunet = True
            if not self.tracker.should_infer_face(track):
                run_yunet = False
            else:
                destination = self.dispatcher.decide_destination(complexity.c_vis)
                if destination == ProcessingDestination.DROP:
                    run_yunet = False

            face_raw = None
            if run_yunet:
                roi, roi_coords = self.roi_extractor.extract(frame, track.bbox)
                face_raw = self.yunet.infer(roi)
                
                if face_raw is not None:
                    nx1, ny1, _, _ = roi_coords
                    face_raw.right_eye = (face_raw.right_eye[0] + nx1, face_raw.right_eye[1] + ny1)
                    face_raw.left_eye = (face_raw.left_eye[0] + nx1, face_raw.left_eye[1] + ny1)
                    face_raw.nose_tip = (face_raw.nose_tip[0] + nx1, face_raw.nose_tip[1] + ny1)
                    face_raw.right_mouth = (face_raw.right_mouth[0] + nx1, face_raw.right_mouth[1] + ny1)
                    face_raw.left_mouth = (face_raw.left_mouth[0] + nx1, face_raw.left_mouth[1] + ny1)

            # --- Tracking de rostro: da continuidad usando Kalman si YuNet falla ---
            smoothed_landmarks = self.face_tracker.update(track.track_id, face_raw)
            if not smoothed_landmarks:
                continue  # sin historial ni detección nueva: nada que evaluar

            face_conf = self.face_tracker.get_confidence(track.track_id)
            if face_conf < 0.4:
                continue

            right_eye = smoothed_landmarks["right_eye"]
            left_eye = smoothed_landmarks["left_eye"]
            nose_tip = smoothed_landmarks["nose_tip"]
            right_mouth = smoothed_landmarks["right_mouth"]
            left_mouth = smoothed_landmarks["left_mouth"]

            # Objeto ligero para reutilizar draw_overlays sin cambiar su firma
            face_for_overlay = type("FaceView", (), {
                "right_eye": right_eye, "left_eye": left_eye, "nose_tip": nose_tip,
                "right_mouth": right_mouth, "left_mouth": left_mouth, "conf": face_conf,
                "bbox": track.bbox
            })()
            faces.append(face_for_overlay)

            # Orden EXACTO requerido por HeadPoseEstimator:
            # right_eye, left_eye, nose_tip, right_mouth, left_mouth
            image_points = np.array([
                right_eye, left_eye, nose_tip, right_mouth, left_mouth
            ], dtype=np.float64)

            try:
                pose = self.head_pose.estimate(image_points)
            except Exception:
                continue

            # Descarta poses con error de reproyección masivo (PnP roto)
            if pose.reprojection_error > 150.0:
                continue

            yaw_smooth = self.smoother.smooth(track.track_id, "yaw", pose.yaw)
            pitch_smooth = self.smoother.smooth(track.track_id, "pitch", pose.pitch)

            gaze_vector = self.gaze_tracker.compute_gaze_vector(pose.rotation_vector)
            gaze_result = self.gaze_tracker.evaluate_focal_cone(gaze_vector)

            ear_value = self.ear_calc.compute_ear_from_yunet(
                right_eye, left_eye, nose_tip, right_mouth, left_mouth
            )
            ear_state = self.ear_calc.update(ear_value, confidence=face_conf)

            is_low_attention = (ear_state["is_drowsy"] or
                                 abs(yaw_smooth) > self.yaw_limit or
                                 abs(pitch_smooth) > self.pitch_limit)
            debounced = self.debouncer.register(track.track_id, is_low_attention)

            event = self.attention_model.compute(
                track_id=track.track_id, yaw=yaw_smooth, pitch=pitch_smooth,
                gaze_in_cone=gaze_result.in_focal_cone,
                gaze_angle_dev=gaze_result.angle_deviation_deg,
                is_drowsy=ear_state["is_drowsy"], closed_frames=ear_state["closed_frames"],
                drowsy_frames_limit=self.drowsy_frames_limit,
                reprojection_error=pose.reprojection_error,
                debounced_alert=debounced
            )
            events.append(event)

        annotated = VideoWidget.draw_overlays(frame, tracks, faces, events)

        # % de atención promedio de todos los rostros evaluados en el frame
        avg_attention_pct = (
            sum(e.attention_percentage for e in events) / len(events)
        ) if events else 0.0
        avg_stride_k = (sum(stride_ks) / len(stride_ks)) if stride_ks else 0.0

        metrics = {
            "fps": fps,
            "n_pers": len(tracks),
            "c_vis": complexity.c_vis,
            "avg_stride_k": avg_stride_k,
            "avg_attention": avg_attention_pct,  # ahora en %, no en índice 0-1
            "events": events
        }
        return annotated, metrics