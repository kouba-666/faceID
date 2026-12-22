"""Local real-photo enrollment, identification and liveness service.

Everything is processed on this machine.  Raw photos and camera frames stay in
memory; only a nickname and an L2-normalised ArcFace embedding are persisted in
HTML/.local/real_profiles.json (ignored by git).
"""
from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass, field
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any
from uuid import uuid4

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

try:  # imported lazily at runtime after dependencies have been installed
    import faceliveness
except Exception as _faceliveness_error:  # pragma: no cover - shown in UI status
    faceliveness = None
    FACELIVENESS_IMPORT_ERROR = str(_faceliveness_error)
else:
    FACELIVENESS_IMPORT_ERROR = ""

DEFAULT_MATCH_THRESHOLD = 0.40
MIN_MATCH_THRESHOLD = 0.25
MAX_MATCH_THRESHOLD = 0.75
MATCH_MARGIN = 0.05
DEFAULT_LIVENESS_THRESHOLD = 0.55
MIN_CAPTURE_QUALITY = 0.12

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_FRAME_BYTES = 2 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000
MAX_FRAME_PIXELS = 4_000_000
MAX_FRAMES_PER_BATCH = 16
MAX_LIVENESS_SESSIONS = 12
LIVENESS_CHALLENGE_COUNT = 3
LIVENESS_TOTAL_TIMEOUT_MS = 30_000
LIVENESS_STEP_TIMEOUT_MS = 12_000
LIVENESS_FACE_LOST_MS = 4_500
LIVENESS_SESSION_TTL_SECONDS = 75.0
LIVENESS_RESULT_TTL_SECONDS = 45.0

IMAGE_DATA_URL_RE = re.compile(
    r"^data:(image/(?:jpeg|jpg|png|webp));base64,([A-Za-z0-9+/=\r\n]+)$",
    re.IGNORECASE | re.DOTALL,
)

CHALLENGE_LABELS = {
    "blink": "请眨眼一次",
    "turn_left": "请将头向左侧转动",
    "turn_right": "请将头向右侧转动",
    "open_mouth": "请张开嘴",
}

CHALLENGE_SHORT_LABELS = {
    "blink": "眨眼",
    "turn_left": "向左转头",
    "turn_right": "向右转头",
    "open_mouth": "张嘴",
}

FAIL_MESSAGES = {
    "timeout": "活体检测总时长超时，请重新开始并连续完成动作。",
    "step_timeout": "单个动作超时，请重新开始并跟随屏幕提示。",
    "face_lost": "检测过程中人脸离开画面，请保持整张脸位于取景框内。",
    "multiple_faces": "画面中出现多张人脸，请确保画面中只有你一人。",
    "spoof_suspected": "被动活体评分偏低，疑似照片、屏幕翻拍或遮挡。",
}

STATUS_MESSAGES = {
    "no_face": "未检测到清晰的人脸，请使用正面、光线充足的真实照片。",
    "multiple_faces": "检测到多张人脸，请使用只包含你本人的单人正脸照片。",
    "liveness_failed": "单图被动活体评分未达到阈值，已阻止本次识别或注册。",
    "low_quality": "人脸质量偏低，请靠近镜头、保持正脸、避免模糊和强逆光。",
    "no_profiles": "还没有注册真实身份，请先上传照片或完成摄像头活体后注册。",
    "unknown": "没有找到可信匹配：最高相似度未同时满足阈值与身份区分度要求。",
    "matched": "身份匹配成功，已通过真实特征与活体校验。",
    "enrolled": "已在本机注册真实身份，仅保存昵称与人脸特征向量。",
    "updated": "已为同名身份追加样本并更新特征均值。",
    "deleted": "已从本机身份库删除该身份的特征。",
}

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class PhotoError(Exception):
    """Expected client-facing error raised by the local photo service."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass
class LivenessSession:
    session_id: str
    engine: Any
    challenges: list[str]
    created_at: float
    last_activity: float
    total_timeout_ms: int
    step_timeout_ms: int
    last_timestamp_ms: int = -1
    frames_processed: int = 0
    real_scores: list[float] = field(default_factory=list)
    done: bool = False
    status: str = "in_progress"
    fail_reason: str | None = None
    current_challenge: str | None = None
    remaining: int | None = None
    capture_png: bytes | None = None
    capture_quality: float | None = None
    completed_at: float | None = None
    consumed: bool = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _normalize(vector: Any) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size != 512 or not np.all(np.isfinite(arr)):
        raise PhotoError("人脸特征维度异常，无法完成本次比对。", 500)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise PhotoError("人脸特征无效，请换一张更清晰的照片重试。", 422)
    return arr / norm


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class PhotoService:
    def __init__(
        self,
        root: Path | None = None,
        local_dir: Path | None = None,
        *,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
        liveness_threshold: float = DEFAULT_LIVENESS_THRESHOLD,
        min_capture_quality: float = MIN_CAPTURE_QUALITY,
    ) -> None:
        self.web_dir = Path(__file__).resolve().parent
        self.root = Path(root) if root is not None else self.web_dir.parent
        self.local_dir = Path(local_dir) if local_dir is not None else self.web_dir / ".local"
        self.store_path = self.local_dir / "real_profiles.json"
        self.model_path = self.root / "models" / "w600k_r50.onnx"
        self.match_threshold = float(match_threshold)
        self.liveness_threshold = float(liveness_threshold)
        self.min_capture_quality = float(min_capture_quality)
        self._lock = threading.RLock()
        self._embedder: Any = None
        self._liveness_sessions: dict[str, LivenessSession] = {}
        self._load_warning = ""
        self._profiles: list[dict[str, Any]] = self._load_profiles()

    # ------------------------------------------------------------- persistence
    def _load_profiles(self) -> list[dict[str, Any]]:
        if not self.store_path.is_file():
            return []
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            self._load_warning = "本地身份文件无法解析，已忽略旧数据。"
            return []
        items = raw.get("profiles", []) if isinstance(raw, dict) else []
        profiles: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                name = self._clean_name(item.get("name"))
                vector = _normalize(item.get("embedding"))
                profile_id = str(item.get("id") or ("p_" + uuid4().hex[:10]))
                samples = max(1, int(item.get("samples", 1)))
                level = str(item.get("liveness_level", "upload"))
                if level not in {"upload", "camera"}:
                    level = "upload"
                profiles.append({
                    "id": profile_id,
                    "name": name,
                    "embedding": [float(x) for x in vector],
                    "samples": samples,
                    "liveness_level": level,
                    "created_at": str(item.get("created_at") or _utc_now()),
                    "updated_at": str(item.get("updated_at") or _utc_now()),
                })
            except Exception:
                continue
        return profiles

    def _save_profiles(self) -> None:
        self.local_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "warning": "仅保存昵称与人脸特征向量，不保存原始照片；请勿提交到版本库。",
            "updated_at": _utc_now(),
            "profiles": self._profiles,
        }
        temp_path = self.local_dir / "real_profiles.json.tmp"
        temp_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        os.replace(temp_path, self.store_path)

    def _public_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": profile["id"],
            "name": profile["name"],
            "samples": int(profile["samples"]),
            "liveness_level": profile["liveness_level"],
            "created_at": profile["created_at"],
            "updated_at": profile["updated_at"],
        }

    def public_profiles(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._public_profile(item) for item in self._profiles]

    # ---------------------------------------------------------------- resources
    def _require_resources(self) -> None:
        if faceliveness is None:
            raise PhotoError(
                "真实照片组件 faceliveness 未安装或无法加载："
                + (FACELIVENESS_IMPORT_ERROR or "未知错误"),
                503,
            )
        if not self.model_path.is_file():
            raise PhotoError(
                "找不到真实的 ArcFace 权重 models/w600k_r50.onnx，请先合并已有模型分片。",
                503,
            )

    def _get_embedder(self) -> Any:
        self._require_resources()
        if self._embedder is None:
            try:
                from faceid.member_a.lfw_embedder import ArcFaceEmbedder
            except Exception as exc:  # pragma: no cover - environment specific
                raise PhotoError(f"无法导入项目 ArcFace 实现：{exc}", 503) from exc
            self._embedder = ArcFaceEmbedder(model_path=str(self.model_path))
        return self._embedder

    def _embed_image(self, face_image: Image.Image) -> np.ndarray:
        embedder = self._get_embedder()
        try:
            vector = embedder.embed(face_image.convert("RGB"))
        except FileNotFoundError as exc:
            raise PhotoError(str(exc), 503) from exc
        except Exception as exc:  # onnxruntime / IO errors
            raise PhotoError(f"ArcFace 特征提取失败：{type(exc).__name__}", 500) from exc
        return _normalize(vector)

    def status(self) -> dict[str, Any]:
        self._cleanup_liveness_sessions()
        has_faceliveness = faceliveness is not None
        arcface_present = self.model_path.is_file()
        return {
            "available": bool(has_faceliveness and arcface_present),
            "backend": {
                "arcface": "w600k_r50.onnx",
                "arcface_present": arcface_present,
                "arcface_loaded": self._embedder is not None,
                "faceliveness": ("faceliveness " + faceliveness.version()) if has_faceliveness else None,
                "faceliveness_present": has_faceliveness,
                "face_models": "bundled" if has_faceliveness else "missing",
                "error": FACELIVENESS_IMPORT_ERROR if not has_faceliveness else "",
            },
            "thresholds": {
                "match": self.match_threshold,
                "match_min": MIN_MATCH_THRESHOLD,
                "match_max": MAX_MATCH_THRESHOLD,
                "margin": MATCH_MARGIN,
                "liveness": self.liveness_threshold,
                "min_capture_quality": self.min_capture_quality,
            },
            "profiles": self.public_profiles(),
            "profiles_count": len(self._profiles),
            "limits": {
                "image_max_bytes": MAX_IMAGE_BYTES,
                "frame_max_bytes": MAX_FRAME_BYTES,
                "max_frames_per_batch": MAX_FRAMES_PER_BATCH,
                "liveness_challenges": LIVENESS_CHALLENGE_COUNT,
                "liveness_total_timeout_ms": LIVENESS_TOTAL_TIMEOUT_MS,
            },
            "store_warning": self._load_warning,
            "notice": "照片与摄像头帧仅在本机内存中处理，不保存原图；活体检测为课程演示级，不是生产门禁安全保证。",
        }

    # ------------------------------------------------------------- validation
    @staticmethod
    def _clean_name(raw: Any) -> str:
        if not isinstance(raw, str):
            raise PhotoError("请输入身份昵称。")
        value = " ".join(raw.replace("\x00", " ").split())
        if not value or len(value) > 24:
            raise PhotoError("昵称长度需为 1–24 个字符。")
        if any(ord(ch) < 32 for ch in value):
            raise PhotoError("昵称包含不可用字符。")
        return value

    def _validate_threshold(self, raw: Any) -> float:
        if raw is None:
            return float(self.match_threshold)
        if isinstance(raw, bool):
            raise PhotoError("匹配阈值必须是数字。")
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise PhotoError("匹配阈值必须是数字。") from exc
        if not math.isfinite(value) or not (MIN_MATCH_THRESHOLD <= value <= MAX_MATCH_THRESHOLD):
            raise PhotoError(
                f"匹配阈值需在 {MIN_MATCH_THRESHOLD:.2f}–{MAX_MATCH_THRESHOLD:.2f} 之间。"
            )
        return value

    @staticmethod
    def _require_consent(consent: Any) -> None:
        if consent is not True:
            raise PhotoError("请先勾选同意：仅在本机处理照片/摄像头帧并保存人脸特征。")

    def _decode_data_url(
        self,
        data_url: Any,
        *,
        max_bytes: int,
        max_pixels: int,
    ) -> Image.Image:
        if not isinstance(data_url, str):
            raise PhotoError("缺少图片数据，请重新选择照片。")
        match = IMAGE_DATA_URL_RE.match(data_url.strip())
        if match is None:
            raise PhotoError("仅支持 JPG、PNG 或 WebP 图片。", 415)
        payload = match.group(2)
        if len(payload) > (max_bytes * 4 // 3) + 1024:
            raise PhotoError("图片体积过大，请选择较小的照片。", 413)
        try:
            raw = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise PhotoError("图片编码无效，请重新选择照片。", 400) from exc
        if not raw or len(raw) > max_bytes:
            raise PhotoError("图片为空或超过大小限制。", 413)
        return self._decode_image_bytes(raw, max_pixels=max_pixels)

    def _decode_image_bytes(self, raw: bytes, *, max_pixels: int) -> Image.Image:
        try:
            with Image.open(io.BytesIO(raw)) as probe:
                image_format = (probe.format or "").upper()
                if image_format not in {"JPEG", "PNG", "WEBP"}:
                    raise PhotoError("仅支持 JPG、PNG 或 WebP 图片。", 415)
                width, height = probe.size
                if width < 48 or height < 48:
                    raise PhotoError("图片分辨率过低，无法检测人脸。", 422)
                if width * height > max_pixels:
                    raise PhotoError("图片像素数过大，请先缩小到普通照片尺寸。", 413)
                probe.verify()
            with Image.open(io.BytesIO(raw)) as source:
                upright = ImageOps.exif_transpose(source)
                rgb = upright.convert("RGB")
                rgb.load()
            return rgb
        except PhotoError:
            raise
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise PhotoError("无法解析图片，请确认文件没有损坏。", 422) from exc

    # ------------------------------------------------------------ still photo
    def _inspect_still(self, image_data_url: Any) -> tuple[str, Image.Image | None, dict[str, Any]]:
        image = self._decode_data_url(
            image_data_url,
            max_bytes=MAX_IMAGE_BYTES,
            max_pixels=MAX_IMAGE_PIXELS,
        )
        if faceliveness is None:
            raise PhotoError("真实照片活体组件未安装，无法处理照片。", 503)
        try:
            array = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
            engine = faceliveness.Engine(
                ["blink"],
                total_timeout_ms=15_000,
                step_timeout_ms=12_000,
                face_lost_ms=8_000,
                capture_size=112,
            )
            result = engine.process(array, 0, format="rgb")
            face_count = int(result.face_count)
            scores: list[float] = []
            if result.real_score is not None:
                scores.append(float(result.real_score))
            for index in range(1, 4):
                if face_count != 1:
                    break
                if scores and engine.capture is not None:
                    break
                result = engine.process(array, index * 40, format="rgb")
                face_count = int(result.face_count)
                if result.real_score is not None:
                    scores.append(float(result.real_score))
        except PhotoError:
            raise
        except Exception as exc:
            raise PhotoError(f"人脸检测失败：{type(exc).__name__}", 422) from exc

        info: dict[str, Any] = {
            "mode": "upload",
            "mode_label": "单图被动活体",
            "passed": False,
            "real_score": None,
            "threshold": self.liveness_threshold,
            "capture_quality": None,
        }
        if face_count == 0:
            return "no_face", None, info
        if face_count > 1:
            return "multiple_faces", None, info
        capture = engine.capture
        if capture is None:
            return "no_face", None, info
        real_score = float(np.mean(scores)) if scores else 0.0
        quality = float(capture.quality)
        info["real_score"] = round(real_score, 4)
        info["capture_quality"] = round(quality, 4)
        if real_score < self.liveness_threshold:
            return "liveness_failed", None, info
        if quality < self.min_capture_quality:
            return "low_quality", None, info
        try:
            face_image = Image.open(io.BytesIO(capture.png)).convert("RGB")
            face_image.load()
        except Exception as exc:
            raise PhotoError("对齐后的人脸图像无效，请重试。", 422) from exc
        info["passed"] = True
        return "ok", face_image, info

    def _rejected_for_status(
        self,
        status: str,
        info: dict[str, Any],
        *,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "status": status,
            "passed": False,
            "message": STATUS_MESSAGES.get(status, "请求未通过。"),
            "liveness": info,
            "profiles_count": len(self._profiles),
        }
        if threshold is not None:
            payload["threshold"] = threshold
        return payload

    # --------------------------------------------------------- active liveness
    def _cleanup_liveness_sessions(self) -> None:
        now = time.monotonic()
        with self._lock:
            for session_id, session in list(self._liveness_sessions.items()):
                expired = False
                if session.consumed and now - session.last_activity > 8.0:
                    expired = True
                elif now - session.created_at > LIVENESS_SESSION_TTL_SECONDS:
                    expired = True
                elif (
                    session.completed_at is not None
                    and now - session.completed_at > LIVENESS_RESULT_TTL_SECONDS
                ):
                    expired = True
                if expired:
                    self._liveness_sessions.pop(session_id, None)

    def start_liveness(self, *, consent: Any) -> dict[str, Any]:
        self._require_consent(consent)
        self._require_resources()
        self._cleanup_liveness_sessions()
        with self._lock:
            if len(self._liveness_sessions) >= MAX_LIVENESS_SESSIONS:
                oldest_id = min(
                    self._liveness_sessions,
                    key=lambda key: self._liveness_sessions[key].created_at,
                )
                self._liveness_sessions.pop(oldest_id, None)
            try:
                engine = faceliveness.Engine.random(
                    LIVENESS_CHALLENGE_COUNT,
                    total_timeout_ms=LIVENESS_TOTAL_TIMEOUT_MS,
                    step_timeout_ms=LIVENESS_STEP_TIMEOUT_MS,
                    face_lost_ms=LIVENESS_FACE_LOST_MS,
                    min_real_score=self.liveness_threshold,
                    capture_size=112,
                )
            except Exception as exc:
                raise PhotoError(f"无法初始化活体会话：{type(exc).__name__}", 500) from exc
            session_id = secrets.token_urlsafe(18)
            challenges = list(engine.challenges)
            now = time.monotonic()
            session = LivenessSession(
                session_id=session_id,
                engine=engine,
                challenges=challenges,
                created_at=now,
                last_activity=now,
                total_timeout_ms=LIVENESS_TOTAL_TIMEOUT_MS,
                step_timeout_ms=LIVENESS_STEP_TIMEOUT_MS,
                current_challenge=challenges[0] if challenges else None,
                remaining=len(challenges),
            )
            self._liveness_sessions[session_id] = session
            return {
                "session_id": session_id,
                "status": "in_progress",
                "challenges": challenges,
                "challenge_labels": [CHALLENGE_LABELS.get(item, item) for item in challenges],
                "challenge_short_labels": [CHALLENGE_SHORT_LABELS.get(item, item) for item in challenges],
                "current_challenge": session.current_challenge,
                "current_label": CHALLENGE_LABELS.get(session.current_challenge, "") if session.current_challenge else "",
                "remaining": session.remaining,
                "total_challenges": len(challenges),
                "total_timeout_ms": LIVENESS_TOTAL_TIMEOUT_MS,
                "step_timeout_ms": LIVENESS_STEP_TIMEOUT_MS,
                "passive_threshold": self.liveness_threshold,
                "message": "请保持正脸位于取景框内，按屏幕提示完成动作。",
            }

    @staticmethod
    def _liveness_score(session: LivenessSession) -> float | None:
        if not session.real_scores:
            return None
        return round(float(np.mean(session.real_scores)), 4)

    def _liveness_payload(self, session: LivenessSession, face_count: int | None = None) -> dict[str, Any]:
        total = len(session.challenges)
        remaining = session.remaining
        if session.done:
            completed = total if session.status == "passed" else max(0, total - (remaining or 0))
        else:
            completed = max(0, total - (remaining if remaining is not None else total))
        if session.status == "passed":
            message = "活体检测通过。可以继续用本次采集的人脸进行识别或注册。"
        elif session.status == "failed":
            message = FAIL_MESSAGES.get(session.fail_reason or "", "活体检测未通过，请重新开始。")
        else:
            current = session.current_challenge
            message = CHALLENGE_LABELS.get(current, "请保持正脸位于取景框内。") if current else "请保持正脸位于取景框内。"
        return {
            "session_id": session.session_id,
            "status": session.status,
            "done": session.done,
            "challenges": list(session.challenges),
            "challenge_labels": [CHALLENGE_SHORT_LABELS.get(item, item) for item in session.challenges],
            "current_challenge": session.current_challenge,
            "current_label": CHALLENGE_LABELS.get(session.current_challenge, "") if session.current_challenge else "",
            "remaining": session.remaining,
            "total_challenges": total,
            "completed_challenges": completed,
            "face_count": face_count,
            "liveness_score": self._liveness_score(session),
            "passive_threshold": self.liveness_threshold,
            "capture_quality": round(session.capture_quality, 4) if session.capture_quality is not None else None,
            "fail_reason": session.fail_reason,
            "message": message,
        }

    def process_liveness_frames(self, session_id: Any, frames: Any) -> dict[str, Any]:
        if not isinstance(session_id, str) or not session_id:
            raise PhotoError("缺少有效的活体会话编号。")
        if not isinstance(frames, list) or not frames or len(frames) > MAX_FRAMES_PER_BATCH:
            raise PhotoError(f"每批需提交 1–{MAX_FRAMES_PER_BATCH} 帧画面。")
        self._require_resources()
        decoded: list[tuple[int, np.ndarray]] = []
        for index, frame in enumerate(frames):
            if not isinstance(frame, dict):
                raise PhotoError("活体帧参数格式无效。")
            raw_ts = frame.get("timestamp_ms")
            if isinstance(raw_ts, bool):
                raise PhotoError("活体帧时间戳无效。")
            try:
                timestamp = int(raw_ts)
            except (TypeError, ValueError) as exc:
                raise PhotoError("活体帧时间戳无效。") from exc
            if timestamp < 0:
                raise PhotoError("活体帧时间戳无效。")
            image = self._decode_data_url(
                frame.get("image_data_url"),
                max_bytes=MAX_FRAME_BYTES,
                max_pixels=MAX_FRAME_PIXELS,
            )
            array = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
            decoded.append((timestamp, array))
        with self._lock:
            self._cleanup_liveness_sessions()
            session = self._liveness_sessions.get(session_id)
            if session is None:
                raise PhotoError("活体会话不存在或已过期，请重新开始。", 410)
            if session.done:
                return self._liveness_payload(session)
            last_result = None
            try:
                for timestamp, array in decoded:
                    if session.done:
                        break
                    if timestamp <= session.last_timestamp_ms:
                        timestamp = session.last_timestamp_ms + 1
                    result = session.engine.process(array, timestamp, format="rgb")
                    last_result = result
                    session.last_timestamp_ms = timestamp
                    session.frames_processed += 1
                    session.last_activity = time.monotonic()
                    if result.real_score is not None:
                        session.real_scores.append(float(result.real_score))
                    session.current_challenge = result.current_challenge
                    session.remaining = result.remaining
                    if result.done:
                        session.done = True
                        session.status = str(result.status)
                        session.fail_reason = result.fail_reason
                        session.completed_at = time.monotonic()
                        session.current_challenge = None
                        session.remaining = 0
                        if session.status == "passed":
                            capture = session.engine.capture
                            if capture is None:
                                session.status = "failed"
                                session.fail_reason = "face_lost"
                            else:
                                session.capture_png = capture.png
                                session.capture_quality = float(capture.quality)
                        break
            except Exception as exc:
                raise PhotoError(f"活体帧处理失败：{type(exc).__name__}", 422) from exc
            face_count = int(last_result.face_count) if last_result is not None else None
            return self._liveness_payload(session, face_count=face_count)

    def _take_liveness_capture(self, session_id: Any) -> tuple[Image.Image, dict[str, Any]]:
        if not isinstance(session_id, str) or not session_id:
            raise PhotoError("缺少有效的活体会话编号。")
        self._cleanup_liveness_sessions()
        with self._lock:
            session = self._liveness_sessions.get(session_id)
            if session is None:
                raise PhotoError("活体会话不存在、已过期或已使用，请重新开始活体检测。", 410)
            if session.consumed:
                raise PhotoError("本次活体结果已使用，请重新完成一次活体检测。", 409)
            if not session.done or session.status != "passed":
                raise PhotoError("活体检测尚未通过，不能用于识别或注册。", 409)
            if session.completed_at is not None and time.monotonic() - session.completed_at > LIVENESS_RESULT_TTL_SECONDS:
                self._liveness_sessions.pop(session_id, None)
                raise PhotoError("本次活体结果已过期，请重新开始活体检测。", 410)
            if session.capture_png is None:
                raise PhotoError("活体通过但未取得有效人脸帧，请重新开始。", 409)
            try:
                image = Image.open(io.BytesIO(session.capture_png)).convert("RGB")
                image.load()
            except Exception as exc:
                raise PhotoError("活体人脸帧无法解析，请重新开始。", 422) from exc
            session.consumed = True
            session.last_activity = time.monotonic()
            info = {
                "mode": "camera",
                "mode_label": "摄像头动作活体",
                "passed": True,
                "real_score": self._liveness_score(session),
                "threshold": self.liveness_threshold,
                "capture_quality": round(session.capture_quality, 4) if session.capture_quality is not None else None,
                "challenges": list(session.challenges),
                "challenges_passed": len(session.challenges),
            }
            return image, info

    # -------------------------------------------------------------- public API
    def enroll(
        self,
        *,
        name: Any,
        consent: Any,
        image_data_url: Any = None,
        liveness_session_id: Any = None,
    ) -> dict[str, Any]:
        self._require_consent(consent)
        clean_name = self._clean_name(name)
        self._require_resources()
        if liveness_session_id is not None:
            face_image, liveness = self._take_liveness_capture(liveness_session_id)
        else:
            if image_data_url is None:
                raise PhotoError("请先选择一张照片，或完成一次摄像头活体检测。")
            status, face_image, info = self._inspect_still(image_data_url)
            if status != "ok" or face_image is None:
                return self._rejected_for_status(status, info)
            liveness = info
        vector = self._embed_image(face_image)
        with self._lock:
            existing = None
            for item in self._profiles:
                if item["name"].casefold() == clean_name.casefold():
                    existing = item
                    break
            now = _utc_now()
            if existing is not None:
                count = max(1, int(existing["samples"]))
                old_vector = _normalize(existing["embedding"])
                combined = _normalize(old_vector * count + vector)
                existing["embedding"] = [float(value) for value in combined]
                existing["samples"] = count + 1
                existing["updated_at"] = now
                if liveness.get("mode") == "camera":
                    existing["liveness_level"] = "camera"
                profile = existing
                action = "updated"
            else:
                profile = {
                    "id": "p_" + uuid4().hex[:10],
                    "name": clean_name,
                    "embedding": [float(value) for value in vector],
                    "samples": 1,
                    "liveness_level": "camera" if liveness.get("mode") == "camera" else "upload",
                    "created_at": now,
                    "updated_at": now,
                }
                self._profiles.append(profile)
                action = "enrolled"
            self._save_profiles()
            public_profiles = [self._public_profile(item) for item in self._profiles]
            return {
                "status": action,
                "passed": True,
                "message": STATUS_MESSAGES[action],
                "profile": self._public_profile(profile),
                "liveness": liveness,
                "profiles": public_profiles,
                "profiles_count": len(public_profiles),
            }

    def identify(
        self,
        *,
        consent: Any,
        image_data_url: Any = None,
        liveness_session_id: Any = None,
        threshold: Any = None,
    ) -> dict[str, Any]:
        self._require_consent(consent)
        match_threshold = self._validate_threshold(threshold)
        self._require_resources()
        with self._lock:
            profiles_count = len(self._profiles)
        if profiles_count == 0:
            return {
                "status": "no_profiles",
                "passed": False,
                "message": STATUS_MESSAGES["no_profiles"],
                "liveness": None,
                "threshold": match_threshold,
                "profiles_count": 0,
                "matches": [],
                "top_candidate": None,
            }
        if liveness_session_id is not None:
            face_image, liveness = self._take_liveness_capture(liveness_session_id)
        else:
            if image_data_url is None:
                raise PhotoError("请先选择一张照片，或完成一次摄像头活体检测。")
            status, face_image, info = self._inspect_still(image_data_url)
            if status != "ok" or face_image is None:
                return self._rejected_for_status(status, info, threshold=match_threshold)
            liveness = info
        vector = self._embed_image(face_image)
        with self._lock:
            scored: list[tuple[float, dict[str, Any]]] = []
            for profile in self._profiles:
                try:
                    profile_vector = _normalize(profile["embedding"])
                except PhotoError:
                    continue
                score = float(np.dot(vector, profile_vector))
                if math.isfinite(score):
                    scored.append((_clamp(score, -1.0, 1.0), profile))
            scored.sort(key=lambda item: item[0], reverse=True)
            if not scored:
                return {
                    "status": "no_profiles",
                    "passed": False,
                    "message": STATUS_MESSAGES["no_profiles"],
                    "liveness": liveness,
                    "threshold": match_threshold,
                    "profiles_count": 0,
                    "matches": [],
                    "top_candidate": None,
                }
            top_score, top_profile = scored[0]
            second_score = scored[1][0] if len(scored) > 1 else None
            margin = (top_score - second_score) if second_score is not None else None
            matches = [
                {
                    "profile_id": profile["id"],
                    "name": profile["name"],
                    "score": round(score, 4),
                    "is_top": index == 0,
                }
                for index, (score, profile) in enumerate(scored[:5])
            ]
            if top_score < match_threshold:
                accepted = False
                reason = "below_threshold"
            elif margin is not None and margin < MATCH_MARGIN:
                accepted = False
                reason = "insufficient_margin"
            else:
                accepted = True
                reason = "matched"
            status = "matched" if accepted else "unknown"
            if reason == "insufficient_margin":
                message = "最高分虽达到阈值，但与第二相似身份过于接近，系统判定为不确定。"
            else:
                message = STATUS_MESSAGES[status]
            return {
                "status": status,
                "passed": accepted,
                "reason": reason,
                "message": message,
                "liveness": liveness,
                "threshold": match_threshold,
                "margin_required": MATCH_MARGIN if len(scored) > 1 else None,
                "margin": round(margin, 4) if margin is not None else None,
                "score": round(top_score, 4),
                "top_candidate": matches[0],
                "matched_profile": {"id": top_profile["id"], "name": top_profile["name"]} if accepted else None,
                "matches": matches,
                "profiles_count": len(scored),
            }

    def delete_profile(self, profile_id: Any) -> dict[str, Any]:
        if not isinstance(profile_id, str) or not profile_id.strip() or len(profile_id) > 64:
            raise PhotoError("身份编号无效。")
        with self._lock:
            target = next((item for item in self._profiles if item["id"] == profile_id), None)
            if target is None:
                raise PhotoError("该身份不存在或已经被删除。", 404)
            self._profiles = [item for item in self._profiles if item["id"] != profile_id]
            try:
                self._save_profiles()
            except OSError as exc:
                raise PhotoError("写入本地身份库失败，请检查磁盘权限。", 500) from exc
            public_profiles = [self._public_profile(item) for item in self._profiles]
            return {
                "status": "deleted",
                "passed": True,
                "message": STATUS_MESSAGES["deleted"],
                "deleted": {"id": profile_id, "name": target["name"]},
                "profiles": public_profiles,
                "profiles_count": len(public_profiles),
            }
