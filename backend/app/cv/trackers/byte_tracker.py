"""
ByteTrack Multi-Object Tracker for VisionAI.

SciPy-free implementation.

Features:
- Kalman Filter motion prediction
- Two-stage association
- IoU based greedy matching
- Persistent track IDs
- Lost and removed track management
"""

from __future__ import annotations

import enum
from typing import Optional

import numpy as np
import structlog


logger = structlog.stdlib.get_logger(__name__)


# ============================================================
# TRACK STATES
# ============================================================

class TrackState(enum.IntEnum):
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


# ============================================================
# KALMAN FILTER
# ============================================================

class KalmanFilter:
    """Constant velocity Kalman filter for bounding boxes."""

    def __init__(self) -> None:
        ndim = 4
        dt = 1.0

        self._F = np.eye(
            2 * ndim,
            dtype=np.float64,
        )

        for i in range(ndim):
            self._F[i, ndim + i] = dt

        self._H = np.eye(
            ndim,
            2 * ndim,
            dtype=np.float64,
        )

        self._std_weight_position = 1.0 / 20.0
        self._std_weight_velocity = 1.0 / 160.0

    def initiate(
        self,
        measurement: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:

        measurement = np.asarray(
            measurement,
            dtype=np.float64,
        )

        mean = np.concatenate(
            [
                measurement,
                np.zeros(4, dtype=np.float64),
            ]
        )

        h = max(
            float(measurement[3]),
            1.0,
        )

        std = np.array(
            [
                2.0 * self._std_weight_position * h,
                2.0 * self._std_weight_position * h,
                1e-2,
                2.0 * self._std_weight_position * h,
                10.0 * self._std_weight_velocity * h,
                10.0 * self._std_weight_velocity * h,
                1e-5,
                10.0 * self._std_weight_velocity * h,
            ],
            dtype=np.float64,
        )

        covariance = np.diag(std ** 2)

        return mean, covariance

    def predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:

        h = max(
            float(mean[3]),
            1.0,
        )

        std_pos = np.array(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                1e-2,
                self._std_weight_position * h,
            ],
            dtype=np.float64,
        )

        std_vel = np.array(
            [
                self._std_weight_velocity * h,
                self._std_weight_velocity * h,
                1e-5,
                self._std_weight_velocity * h,
            ],
            dtype=np.float64,
        )

        Q = np.diag(
            np.concatenate(
                [std_pos, std_vel]
            ) ** 2
        )

        mean_pred = self._F @ mean

        covariance_pred = (
            self._F
            @ covariance
            @ self._F.T
            + Q
        )

        return mean_pred, covariance_pred

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:

        h = max(
            float(mean[3]),
            1.0,
        )

        std = np.array(
            [
                self._std_weight_position * h,
                self._std_weight_position * h,
                1e-1,
                self._std_weight_position * h,
            ],
            dtype=np.float64,
        )

        R = np.diag(std ** 2)

        measurement = np.asarray(
            measurement,
            dtype=np.float64,
        )

        innovation = (
            measurement
            - self._H @ mean
        )

        S = (
            self._H
            @ covariance
            @ self._H.T
            + R
        )

        try:
            K = (
                covariance
                @ self._H.T
                @ np.linalg.inv(S)
            )
        except np.linalg.LinAlgError:
            K = (
                covariance
                @ self._H.T
                @ np.linalg.pinv(S)
            )

        new_mean = mean + K @ innovation

        identity = np.eye(
            len(mean),
            dtype=np.float64,
        )

        new_covariance = (
            identity
            - K @ self._H
        ) @ covariance

        return new_mean, new_covariance


# ============================================================
# SINGLE TRACK
# ============================================================

class STrack:
    """Single tracked object."""

    _next_id: int = 1
    _kf: KalmanFilter = KalmanFilter()

    def __init__(
        self,
        bbox: np.ndarray,
        score: float,
        class_id: int = 0,
    ) -> None:

        self.track_id = 0

        self.bbox = np.asarray(
            bbox,
            dtype=np.float64,
        )

        self.score = float(score)
        self.class_id = int(class_id)

        self.state = TrackState.NEW

        self._mean: Optional[np.ndarray] = None
        self._covariance: Optional[np.ndarray] = None

        self.frame_id = 0
        self.start_frame = 0
        self.tracklet_len = 0

        self._is_activated = False

    # --------------------------------------------------------
    # BBOX TO XYAH
    # --------------------------------------------------------

    @staticmethod
    def _bbox_to_xyah(
        bbox: np.ndarray,
    ) -> np.ndarray:

        x1, y1, x2, y2 = bbox

        width = max(
            float(x2 - x1),
            1.0,
        )

        height = max(
            float(y2 - y1),
            1.0,
        )

        center_x = (
            float(x1) + float(x2)
        ) / 2.0

        center_y = (
            float(y1) + float(y2)
        ) / 2.0

        aspect_ratio = width / height

        return np.array(
            [
                center_x,
                center_y,
                aspect_ratio,
                height,
            ],
            dtype=np.float64,
        )

    # --------------------------------------------------------
    # XYAH TO BBOX
    # --------------------------------------------------------

    @staticmethod
    def _xyah_to_bbox(
        xyah: np.ndarray,
    ) -> np.ndarray:

        center_x = float(xyah[0])
        center_y = float(xyah[1])
        aspect_ratio = float(xyah[2])
        height = max(
            float(xyah[3]),
            1.0,
        )

        width = max(
            aspect_ratio * height,
            1.0,
        )

        return np.array(
            [
                center_x - width / 2.0,
                center_y - height / 2.0,
                center_x + width / 2.0,
                center_y + height / 2.0,
            ],
            dtype=np.float64,
        )

    # --------------------------------------------------------
    # ACTIVATE
    # --------------------------------------------------------

    def activate(
        self,
        frame_id: int,
    ) -> None:

        self.track_id = STrack._next_id
        STrack._next_id += 1

        measurement = self._bbox_to_xyah(
            self.bbox
        )

        (
            self._mean,
            self._covariance,
        ) = self._kf.initiate(
            measurement
        )

        self.state = TrackState.TRACKED
        self._is_activated = True

        self.frame_id = frame_id
        self.start_frame = frame_id
        self.tracklet_len = 1

    # --------------------------------------------------------
    # RE-ACTIVATE
    # --------------------------------------------------------

    def re_activate(
        self,
        new_bbox: np.ndarray,
        new_score: float,
        frame_id: int,
    ) -> None:

        measurement = self._bbox_to_xyah(
            new_bbox
        )

        if (
            self._mean is not None
            and self._covariance is not None
        ):
            (
                self._mean,
                self._covariance,
            ) = self._kf.update(
                self._mean,
                self._covariance,
                measurement,
            )

        self.bbox = np.asarray(
            new_bbox,
            dtype=np.float64,
        )

        self.score = float(new_score)

        self.state = TrackState.TRACKED
        self._is_activated = True

        self.frame_id = frame_id
        self.tracklet_len += 1

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    def predict(self) -> None:

        if (
            self._mean is None
            or self._covariance is None
        ):
            return

        (
            self._mean,
            self._covariance,
        ) = self._kf.predict(
            self._mean,
            self._covariance,
        )

        self.bbox = self._xyah_to_bbox(
            self._mean[:4]
        )

    # --------------------------------------------------------
    # UPDATE
    # --------------------------------------------------------

    def update(
        self,
        new_bbox: np.ndarray,
        new_score: float,
        frame_id: int,
    ) -> None:

        measurement = self._bbox_to_xyah(
            new_bbox
        )

        if (
            self._mean is not None
            and self._covariance is not None
        ):
            (
                self._mean,
                self._covariance,
            ) = self._kf.update(
                self._mean,
                self._covariance,
                measurement,
            )

        self.bbox = np.asarray(
            new_bbox,
            dtype=np.float64,
        )

        self.score = float(new_score)

        self.state = TrackState.TRACKED
        self._is_activated = True

        self.frame_id = frame_id
        self.tracklet_len += 1

    # --------------------------------------------------------
    # STATE
    # --------------------------------------------------------

    def mark_lost(self) -> None:
        self.state = TrackState.LOST

    def mark_removed(self) -> None:
        self.state = TrackState.REMOVED

    @property
    def is_activated(self) -> bool:
        return self._is_activated

    @staticmethod
    def reset_id() -> None:
        STrack._next_id = 1


# ============================================================
# IOU
# ============================================================

def compute_iou(
    bbox_a: np.ndarray,
    bbox_b: np.ndarray,
) -> float:

    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b

    ix1 = max(
        float(ax1),
        float(bx1),
    )

    iy1 = max(
        float(ay1),
        float(by1),
    )

    ix2 = min(
        float(ax2),
        float(bx2),
    )

    iy2 = min(
        float(ay2),
        float(by2),
    )

    intersection_width = max(
        0.0,
        ix2 - ix1,
    )

    intersection_height = max(
        0.0,
        iy2 - iy1,
    )

    intersection = (
        intersection_width
        * intersection_height
    )

    area_a = (
        max(
            0.0,
            float(ax2 - ax1),
        )
        * max(
            0.0,
            float(ay2 - ay1),
        )
    )

    area_b = (
        max(
            0.0,
            float(bx2 - bx1),
        )
        * max(
            0.0,
            float(by2 - by1),
        )
    )

    union = (
        area_a
        + area_b
        - intersection
    )

    if union <= 0:
        return 0.0

    return float(
        intersection / union
    )


# ============================================================
# BYTE TRACKER
# ============================================================

class ByteTracker:
    """SciPy-free ByteTrack implementation."""

    def __init__(
        self,
        high_threshold: float = 0.5,
        low_threshold: float = 0.1,
        match_threshold: float = 0.3,
        max_lost_frames: int = 30,
        min_hits: int = 2,
    ) -> None:

        self.high_threshold = float(
            high_threshold
        )

        self.low_threshold = float(
            low_threshold
        )

        self.match_threshold = float(
            match_threshold
        )

        self.max_lost_frames = int(
            max_lost_frames
        )

        self.min_hits = int(
            min_hits
        )

        self.tracked_tracks: list[STrack] = []
        self.lost_tracks: list[STrack] = []
        self.removed_tracks: list[STrack] = []

        self.frame_id = 0

        logger.info(
            "byte_tracker.initialised",
            high_threshold=self.high_threshold,
            low_threshold=self.low_threshold,
            match_threshold=self.match_threshold,
            max_lost_frames=self.max_lost_frames,
            min_hits=self.min_hits,
        )

    # ========================================================
    # MATCH
    # ========================================================

    @staticmethod
    def _match(
        tracks: list[STrack],
        detections: list[STrack],
        iou_threshold: float,
    ) -> tuple[
        list[tuple[int, int]],
        list[int],
        list[int],
    ]:

        num_tracks = len(tracks)
        num_detections = len(detections)

        # No tracks
        if num_tracks == 0:
            return (
                [],
                [],
                list(range(num_detections)),
            )

        # No detections
        if num_detections == 0:
            return (
                [],
                list(range(num_tracks)),
                [],
            )

        candidates: list[
            tuple[float, int, int]
        ] = []

        # ----------------------------------------------------
        # Calculate possible IoU matches
        # ----------------------------------------------------

        for track_index, track in enumerate(tracks):

            for detection_index, detection in enumerate(
                detections
            ):

                # Different classes are not matched.
                if (
                    track.class_id
                    != detection.class_id
                ):
                    continue

                iou = compute_iou(
                    track.bbox,
                    detection.bbox,
                )

                if iou >= iou_threshold:

                    candidates.append(
                        (
                            iou,
                            track_index,
                            detection_index,
                        )
                    )

        # ----------------------------------------------------
        # Highest IoU first
        # ----------------------------------------------------

        candidates.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        matched_track_indices: set[int] = set()
        matched_detection_indices: set[int] = set()

        matches: list[
            tuple[int, int]
        ] = []

        # ----------------------------------------------------
        # Greedy assignment
        # ----------------------------------------------------

        for (
            iou,
            track_index,
            detection_index,
        ) in candidates:

            if track_index in matched_track_indices:
                continue

            if detection_index in matched_detection_indices:
                continue

            matched_track_indices.add(
                track_index
            )

            matched_detection_indices.add(
                detection_index
            )

            matches.append(
                (
                    track_index,
                    detection_index,
                )
            )

        # ----------------------------------------------------
        # Unmatched tracks
        # ----------------------------------------------------

        unmatched_tracks = [
            index
            for index in range(num_tracks)
            if index
            not in matched_track_indices
        ]

        # ----------------------------------------------------
        # Unmatched detections
        # ----------------------------------------------------

        unmatched_detections = [
            index
            for index in range(num_detections)
            if index
            not in matched_detection_indices
        ]

        return (
            matches,
            unmatched_tracks,
            unmatched_detections,
        )

    # ========================================================
    # UPDATE
    # ========================================================

    def update(
        self,
        detections: list[
            tuple[np.ndarray, float, int]
        ],
    ) -> list[STrack]:

        self.frame_id += 1

        # ----------------------------------------------------
        # SPLIT DETECTIONS
        # ----------------------------------------------------

        high_detections: list[STrack] = []
        low_detections: list[STrack] = []

        for bbox, score, class_id in detections:

            score = float(score)

            if score >= self.high_threshold:

                high_detections.append(
                    STrack(
                        np.asarray(bbox),
                        score,
                        class_id,
                    )
                )

            elif score >= self.low_threshold:

                low_detections.append(
                    STrack(
                        np.asarray(bbox),
                        score,
                        class_id,
                    )
                )

        # ----------------------------------------------------
        # COLLECT EXISTING TRACKS
        # ----------------------------------------------------

        tracked_tracks = [
            track
            for track in self.tracked_tracks
            if track.state
            == TrackState.TRACKED
        ]

        lost_tracks = list(
            self.lost_tracks
        )

        all_tracks = (
            tracked_tracks
            + lost_tracks
        )

        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        for track in all_tracks:
            track.predict()

        # ----------------------------------------------------
        # FIRST ASSOCIATION
        # ----------------------------------------------------

        (
            matches,
            unmatched_track_indices,
            unmatched_detection_indices,
        ) = self._match(
            all_tracks,
            high_detections,
            self.match_threshold,
        )

        # ----------------------------------------------------
        # UPDATE FIRST-STAGE MATCHES
        # ----------------------------------------------------

        for (
            track_index,
            detection_index,
        ) in matches:

            track = all_tracks[
                track_index
            ]

            detection = high_detections[
                detection_index
            ]

            if track.state == TrackState.LOST:

                track.re_activate(
                    detection.bbox,
                    detection.score,
                    self.frame_id,
                )

            else:

                track.update(
                    detection.bbox,
                    detection.score,
                    self.frame_id,
                )

        # ----------------------------------------------------
        # SECOND ASSOCIATION
        # ----------------------------------------------------

        remaining_tracks = [
            all_tracks[index]
            for index in unmatched_track_indices
            if all_tracks[index].state
            == TrackState.TRACKED
        ]

        (
            low_matches,
            low_unmatched_tracks,
            _,
        ) = self._match(
            remaining_tracks,
            low_detections,
            0.2,
        )

        # ----------------------------------------------------
        # UPDATE LOW-CONFIDENCE MATCHES
        # ----------------------------------------------------

        for (
            track_index,
            detection_index,
        ) in low_matches:

            track = remaining_tracks[
                track_index
            ]

            detection = low_detections[
                detection_index
            ]

            track.update(
                detection.bbox,
                detection.score,
                self.frame_id,
            )

        # ----------------------------------------------------
        # MARK LOW-STAGE UNMATCHED AS LOST
        # ----------------------------------------------------

        matched_low_track_ids = {
            id(
                remaining_tracks[
                    track_index
                ]
            )
            for (
                track_index,
                _
            ) in low_matches
        }

        for track_index in low_unmatched_tracks:

            track = remaining_tracks[
                track_index
            ]

            if (
                id(track)
                not in matched_low_track_ids
            ):

                track.mark_lost()

        # ----------------------------------------------------
        # MARK FIRST-STAGE UNMATCHED TRACKS LOST
        # ----------------------------------------------------

        for track_index in unmatched_track_indices:

            track = all_tracks[
                track_index
            ]

            if track.state == TrackState.TRACKED:

                if (
                    id(track)
                    not in matched_low_track_ids
                ):

                    track.mark_lost()

        # ----------------------------------------------------
        # CREATE NEW TRACKS
        # ----------------------------------------------------

        for detection_index in unmatched_detection_indices:

            detection = high_detections[
                detection_index
            ]

            detection.activate(
                self.frame_id
            )

            self.tracked_tracks.append(
                detection
            )

        # ----------------------------------------------------
        # REBUILD TRACK LISTS
        # ----------------------------------------------------

        new_tracked: list[STrack] = []
        new_lost: list[STrack] = []

        # Existing tracked tracks
        for track in self.tracked_tracks:

            if track.state == TrackState.TRACKED:

                new_tracked.append(track)

            elif track.state == TrackState.LOST:

                new_lost.append(track)

        # Existing lost tracks
        for track in self.lost_tracks:

            if track.state == TrackState.TRACKED:

                new_tracked.append(track)

            elif track.state == TrackState.LOST:

                lost_duration = (
                    self.frame_id
                    - track.frame_id
                )

                if (
                    lost_duration
                    <= self.max_lost_frames
                ):

                    new_lost.append(track)

                else:

                    track.mark_removed()

                    self.removed_tracks.append(
                        track
                    )

        # ----------------------------------------------------
        # REMOVE DUPLICATES
        # ----------------------------------------------------

        unique_tracked: list[STrack] = []
        tracked_ids: set[int] = set()

        for track in new_tracked:

            if track.track_id in tracked_ids:
                continue

            tracked_ids.add(
                track.track_id
            )

            unique_tracked.append(
                track
            )

        unique_lost: list[STrack] = []
        lost_ids: set[int] = set()

        for track in new_lost:

            if track.track_id in tracked_ids:
                continue

            if track.track_id in lost_ids:
                continue

            lost_ids.add(
                track.track_id
            )

            unique_lost.append(
                track
            )

        self.tracked_tracks = (
            unique_tracked
        )

        self.lost_tracks = (
            unique_lost
        )

        # ----------------------------------------------------
        # LIMIT REMOVED HISTORY
        # ----------------------------------------------------

        if len(self.removed_tracks) > 1000:

            self.removed_tracks = (
                self.removed_tracks[-500:]
            )

        # ----------------------------------------------------
        # RETURN CONFIRMED TRACKS
        # ----------------------------------------------------

        output = [
            track
            for track in self.tracked_tracks
            if (
                track.is_activated
                and track.tracklet_len
                >= self.min_hits
            )
        ]

        return output

    # ========================================================
    # RESET
    # ========================================================

    def reset(self) -> None:

        self.tracked_tracks.clear()
        self.lost_tracks.clear()
        self.removed_tracks.clear()

        self.frame_id = 0

        STrack.reset_id()

        logger.info(
            "byte_tracker.reset"
        )