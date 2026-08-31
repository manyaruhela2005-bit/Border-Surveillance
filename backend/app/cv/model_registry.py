"""
ONNX Model Registry for VisionAI.

Manages ONNX Runtime inference sessions and automatically loads
the custom CrowdHuman-trained human detection model.

Custom Human Model:
    best.onnx

The custom model is registered under the logical name:
    yolov8n

This means existing pipeline code using:

    registry.get_model("yolov8n")

does not need to be changed.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Optional

import onnxruntime as ort
import structlog


logger = structlog.stdlib.get_logger(__name__)


# ============================================================================
# PROJECT / MODEL PATHS
# ============================================================================

# Project root:
# D:\VisionAI-Aegis-main
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Custom CrowdHuman-trained human detection model.
CUSTOM_HUMAN_MODEL = (
    PROJECT_ROOT
    / "runs"
    / "detect"
    / "runs"
    / "human_detection"
    / "crowdhuman"
    / "weights"
    / "best.onnx"
)


# ============================================================================
# DEFAULT MODEL CATALOGUE
# ============================================================================

# Logical model name -> model file
#
# IMPORTANT:
# Existing pipeline code expects "yolov8n".
# Therefore our custom CrowdHuman model is registered as "yolov8n".
DEFAULT_MODEL_CATALOGUE: dict[str, str] = {
    "yolov8n": str(CUSTOM_HUMAN_MODEL),

    "yolov8n_pose": "yolov8n-pose.onnx",
    "scrfd_2.5g": "scrfd_2.5g_bnkps.onnx",
    "arcface_r100": "arcface_r100.onnx",
    "ppe_yolov8s": "ppe_yolov8s.onnx",
    "plate_detector": "plate_detect.onnx",
    "plate_ocr": "plate_ocr.onnx",
    "fire_detector": "fire_yolov8n.onnx",
    "emotion": "emotion_fer.onnx",
    "vehicle_classifier": "vehicle_attr.onnx",
}


# ============================================================================
# MODEL REGISTRY
# ============================================================================

class ModelRegistry:
    """
    Singleton registry that manages ONNX Runtime inference sessions.

    Models are loaded once and reused across the application.

    Provider priority:
        1. TensorRT
        2. CUDA
        3. CPU

    If TensorRT is installed but cannot actually initialize,
    ONNX Runtime can fall back to CUDA/CPU.
    """

    _instance: Optional["ModelRegistry"] = None
    _init_lock = threading.Lock()

    def __new__(cls) -> "ModelRegistry":
        """Create or return the singleton instance."""

        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._initialised = False
                    cls._instance = instance

        return cls._instance

    def __init__(self) -> None:
        """Initialize the registry once."""

        if self._initialised:
            return

        self._lock = threading.RLock()

        self._sessions: dict[str, ort.InferenceSession] = {}
        self._model_paths: dict[str, str] = {}

        self._providers = self._resolve_providers()
        self._session_options = self._build_session_options()

        self._initialised = True

        logger.info(
            "model_registry.initialised",
            providers=self._providers,
        )

    # ========================================================================
    # PROVIDER DETECTION
    # ========================================================================

    @staticmethod
    def get_available_providers() -> list[str]:
        """
        Return ONNX Runtime execution providers available on this system.
        """

        return ort.get_available_providers()

    def _resolve_providers(self) -> list[str]:
        """
        Select the best available execution provider.

        Priority:
            TensorRT -> CUDA -> CPU
        """

        available = ort.get_available_providers()

        providers: list[str] = []

        if "TensorrtExecutionProvider" in available:
            providers.append("TensorrtExecutionProvider")

        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")

        # CPU fallback
        if "CPUExecutionProvider" in available:
            providers.append("CPUExecutionProvider")

        logger.info(
            "model_registry.providers_resolved",
            available=available,
            selected=providers,
        )

        return providers

    # ========================================================================
    # SESSION OPTIONS
    # ========================================================================

    @staticmethod
    def _build_session_options() -> ort.SessionOptions:
        """
        Build ONNX Runtime session options.
        """

        opts = ort.SessionOptions()

        opts.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        opts.enable_mem_pattern = True
        opts.enable_cpu_mem_arena = True

        cpu_count = os.cpu_count() or 4

        opts.intra_op_num_threads = max(1, cpu_count // 2)
        opts.inter_op_num_threads = max(1, cpu_count // 4)

        # ERROR only
        opts.log_severity_level = 3

        return opts

    # ========================================================================
    # LOAD MODEL
    # ========================================================================

    def load_model(
        self,
        name: str,
        path: str | Path,
        *,
        providers: list[str] | None = None,
    ) -> ort.InferenceSession:
        """
        Load an ONNX model and register it under a logical name.

        If the model is already loaded, the existing session is returned.
        """

        with self._lock:

            # ---------------------------------------------------------------
            # Already loaded
            # ---------------------------------------------------------------

            if name in self._sessions:
                logger.debug(
                    "model_registry.already_loaded",
                    model=name,
                )

                return self._sessions[name]

            # ---------------------------------------------------------------
            # Model path
            # ---------------------------------------------------------------

            model_path = Path(path)

            if not model_path.exists():
                raise FileNotFoundError(
                    f"Model file not found: {model_path}"
                )

            # ---------------------------------------------------------------
            # Providers
            # ---------------------------------------------------------------

            selected_providers = providers or self._providers

            # ---------------------------------------------------------------
            # Create ONNX Runtime session
            # ---------------------------------------------------------------

            try:

                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=self._session_options,
                    providers=selected_providers,
                )

            except Exception as exc:

                logger.error(
                    "model_registry.load_failed",
                    model=name,
                    path=str(model_path),
                    error=str(exc),
                )

                raise RuntimeError(
                    f"Failed to load ONNX model '{name}' "
                    f"from {model_path}: {exc}"
                ) from exc

            # ---------------------------------------------------------------
            # Register session
            # ---------------------------------------------------------------

            self._sessions[name] = session
            self._model_paths[name] = str(model_path)

            # ---------------------------------------------------------------
            # Metadata
            # ---------------------------------------------------------------

            inputs = [
                {
                    "name": inp.name,
                    "shape": inp.shape,
                    "type": inp.type,
                }
                for inp in session.get_inputs()
            ]

            outputs = [
                {
                    "name": out.name,
                    "shape": out.shape,
                    "type": out.type,
                }
                for out in session.get_outputs()
            ]

            active_provider = (
                session.get_providers()[0]
                if session.get_providers()
                else "unknown"
            )

            logger.info(
                "model_registry.model_loaded",
                model=name,
                path=str(model_path),
                provider=active_provider,
                inputs=inputs,
                outputs=outputs,
            )

            return session

    # ========================================================================
    # GET MODEL
    # ========================================================================

    def get_model(self, name: str) -> ort.InferenceSession:
        """
        Retrieve a previously loaded model session.
        """

        session = self._sessions.get(name)

        if session is None:

            available = list(self._sessions.keys())

            raise KeyError(
                f"Model '{name}' is not loaded. "
                f"Available models: {available}"
            )

        return session

    # ========================================================================
    # LOAD ALL MODELS
    # ========================================================================

    def load_all_models(
        self,
        model_dir: str | Path | None = None,
        catalogue: dict[str, str] | None = None,
    ) -> dict[str, bool]:
        """
        Attempt to load all models from the catalogue.

        Missing models are skipped instead of crashing the application.
        """

        # ---------------------------------------------------------------
        # Catalogue
        # ---------------------------------------------------------------

        if catalogue is None:
            catalogue = DEFAULT_MODEL_CATALOGUE

        # ---------------------------------------------------------------
        # Default model directory
        # ---------------------------------------------------------------

        if model_dir is None:
            model_dir = PROJECT_ROOT / "models"
        else:
            model_dir = Path(model_dir)

        results: dict[str, bool] = {}

        # ---------------------------------------------------------------
        # Load each model
        # ---------------------------------------------------------------

        for name, filename in catalogue.items():

            # -----------------------------------------------------------
            # Custom CrowdHuman human detector
            # -----------------------------------------------------------

            if name == "yolov8n":

                model_path = CUSTOM_HUMAN_MODEL

            # -----------------------------------------------------------
            # Other models
            # -----------------------------------------------------------

            else:

                model_path = model_dir / filename

            # -----------------------------------------------------------
            # Load
            # -----------------------------------------------------------

            try:

                self.load_model(
                    name,
                    model_path,
                )

                results[name] = True

            except FileNotFoundError:

                logger.warning(
                    "model_registry.model_not_found",
                    model=name,
                    path=str(model_path),
                )

                results[name] = False

            except RuntimeError as exc:

                logger.error(
                    "model_registry.load_error",
                    model=name,
                    error=str(exc),
                )

                results[name] = False

        # ---------------------------------------------------------------
        # Summary
        # ---------------------------------------------------------------

        loaded = sum(
            1
            for value in results.values()
            if value
        )

        total = len(results)

        logger.info(
            "model_registry.load_all_complete",
            loaded=loaded,
            total=total,
            results=results,
        )

        return results

    # ========================================================================
    # UNLOAD MODEL
    # ========================================================================

    def unload_model(self, name: str) -> None:
        """
        Unload one model.
        """

        with self._lock:

            if name not in self._sessions:
                raise KeyError(
                    f"Model '{name}' is not loaded."
                )

            del self._sessions[name]
            del self._model_paths[name]

            logger.info(
                "model_registry.model_unloaded",
                model=name,
            )

    # ========================================================================
    # UNLOAD ALL
    # ========================================================================

    def unload_all(self) -> None:
        """
        Unload all models.
        """

        with self._lock:

            count = len(self._sessions)

            self._sessions.clear()
            self._model_paths.clear()

            logger.info(
                "model_registry.all_unloaded",
                count=count,
            )

    # ========================================================================
    # LOADED MODELS
    # ========================================================================

    @property
    def loaded_models(self) -> list[str]:
        """
        Return currently loaded model names.
        """

        return list(self._sessions.keys())

    # ========================================================================
    # MODEL INFO
    # ========================================================================

    def get_model_info(self, name: str) -> dict:
        """
        Return information about a loaded model.
        """

        session = self.get_model(name)

        return {
            "name": name,
            "path": self._model_paths.get(name, ""),
            "providers": session.get_providers(),

            "inputs": [
                {
                    "name": inp.name,
                    "shape": inp.shape,
                    "type": inp.type,
                }
                for inp in session.get_inputs()
            ],

            "outputs": [
                {
                    "name": out.name,
                    "shape": out.shape,
                    "type": out.type,
                }
                for out in session.get_outputs()
            ],
        }