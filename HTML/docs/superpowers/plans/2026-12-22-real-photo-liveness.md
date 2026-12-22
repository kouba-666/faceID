# Real Photo Recognition + Liveness Extension Plan

> Executed after the user explicitly approved the real-photo, liveness and frontend refinement scope.

**Goal:** Add local real-photo enrollment/identification, passive photo liveness, and webcam randomized-action liveness without altering the existing synthetic demo algorithms.

**Architecture:** `HTML/photo_service.py` wraps the merged `models/w600k_r50.onnx` ArcFace model and the `faceliveness` on-device detector/landmark/liveness engine. `dashboard.py` exposes `/api/photo/*`; `server.py` serves `js/photo.js` and raises body limits only for photo endpoints. `HTML/js/photo.js` drives upload/camera flows and result cards. Only nickname and normalized 512-D embedding persist under git-ignored `HTML/.local/`.

## Completed Tasks

- [x] Merge `w600k_r50.onnx.part00…08` to `models/w600k_r50.onnx`; keep original parts; verify ONNX input `[None,3,112,112]` and output `[1,512]`.
  - [x] Install `opencv-python-headless==4.13.0.92` and `faceliveness==0.1.0` in `faceid311`.
  - [x] Record dependencies in `HTML/requirements-photo.txt`.
- [x] Implement `PhotoService`: validated JPG/PNG/WebP data URLs, EXIF orientation, max 8MB / 20MP, consent gate, no-face/multiple-face rejection, passive liveness threshold 0.55, quality threshold 0.12, ArcFace embedding, weighted same-name sample averaging, cosine match threshold default 0.40 plus margin 0.05, atomic local profile store, delete.
- [x] Implement active liveness sessions: three random challenges from blink / turn_left / turn_right / open_mouth, 30s total timeout, 12s step timeout, passive `min_real_score=0.55`, one-time aligned 112×112 capture, batch frame upload limits, session TTL and cleanup.
- [x] Wire API: `GET /api/photo/status`; `POST /api/photo/identify`, `/enroll`, `/delete`, `/liveness/start`, `/liveness/frames`; 12MB photo body limits; local-only origin guard; `js/photo.js` static allowlist.
- [x] Build “真实照片识别” page and frontend controller: upload preview/dropzone, consent, register/identify, camera viewfinder, challenge chips, progress, one-time passed state, result cards, liveness gauge, candidate ranking, local profile cards with delete confirmation, threshold slider, privacy boundaries.
- [x] Visual refinement: added global panel/nav/button polish, active navigation accent, asymmetric Real Face Studio layout, glassy cards, responsive 1120/980/760/560 rules, mobile screenshot check at 500px viewport.
- [x] Tests: `HTML/tests/test_photo.py` plus existing `test_web.py`; 17 tests pass. Browser E2E via Edge CDP covered upload preview → enroll → same-person match → stranger reject → delete → camera tab, with 0 browser exceptions. Virtual-camera E2E covered getUserMedia, liveness session start, frame batch loop, failure/retry UI, with 0 browser exceptions.
- [x] Confirm no existing `faceid/` source or `results/` file was modified. Temporary `.local` store is git-ignored.

## Limitations / Boundaries

- Single-photo liveness is passive anti-spoofing only; it cannot prove the subject was live at capture time.
- Camera liveness is course-demo grade and cannot stop high-quality replay/deep-fake attacks; not for production access control.
- Real-photo recognition is intentionally isolated from the synthetic S01–S06 demo and the existing evaluation report.
- User’s own face must be supplied by the user in the browser for personal verification; automated tests use public LFW photos only.
