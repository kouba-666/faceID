# FaceID Web Visualization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the approved local Chinese web dashboard in `HTML/` without editing the existing `faceid` algorithms or running the project before permission.

**Architecture:** `HTML/dashboard.py` adapts the existing Python modules into JSON-safe dictionaries; `HTML/server.py` serves an allowlisted static single page and loopback-only JSON API. The browser uses vanilla JavaScript, responsive CSS, and Canvas/SVG for visualizations. The page labels synthetic data and non-secure simulation explicitly.

**Tech Stack:** Python 3.11 standard library, existing NumPy/Pillow project dependencies, HTML5, CSS, vanilla JavaScript.

**Spec:** `../../../../docs/superpowers/specs/2026-12-21-faceid-web-visualization-design.md`

## Global Constraints

- All new website files stay in `HTML/`.
- Keep `app.py`, `main.py`, `faceid/`, `data/`, and `results/` unchanged.
- Do not install dependencies, download model weights, or change Python environments.
- Bind the server to `127.0.0.1` only and refuse arbitrary file paths.
- Use synthetic demo embeddings by default; do not read real student photos or display LFW names.
- Do not run project code, tests, server, models, or evaluation until the user expressly approves debugging.

## Review Focus

- Invalid sample/user combinations must fail before mutating scheme A state.
- A revoked template must return no score and reissue must increment its version.
- A gray-zone event must require review and reject duplicate review attempts.
- Plaintext simulation must never expose mock ciphertext bytes as encryption evidence.
- Missing `results/evaluation.json` must not prevent live demos from working.

---

### Task 1: Dashboard adapter

**Files:** Create `HTML/dashboard.py`; test with `HTML/tests/test_web.py`.

**Interfaces:** `Dashboard(root=Path(...))`, `Dashboard.get(path: str, params: dict) -> dict`, `Dashboard.post(path: str, body: dict) -> dict`, `RequestError`.

- [x] Write the contract tests in `HTML/tests/test_web.py` for overview, ranking, invalid inputs, revoke/reissue, alternative channels, gray-zone review, simulation, and a missing snapshot.
- [x] After user approval, full test suite was run after implementation (17 tests passed); the initial red-step was not executed before coding because testing permission was withheld until later.
- [x] Initialize the existing synthetic dataset, baseline matcher, cancelable engine and door workflow once per service process.
- [x] Implement allowlisted GET/POST routing, strict string/bool validation, JSON-safe scalar conversion, scheme A in-memory history and scheme B audit/review handling.
- [x] Implement lazy `get_matcher()` comparison for scheme C and include ciphertext fields only when `artifact.is_secure` is true.
- [x] Read the existing evaluation and member evidence files as bounded, sanitized JSON summaries.
- [x] After user approval, run the contract tests and fix only adapter-level failures.

### Task 2: Local HTTP service and launcher

**Files:** Create `HTML/server.py`, `HTML/启动网站.bat`; test with `HTML/tests/test_web.py`.

**Interfaces:** `make_server(port: int)` returns a `ThreadingHTTPServer`; request handler serves `/`, `/css/style.css`, `/js/app.js`, `/js/face.js`, `/js/snapshot.js`, `/assets/logo.svg`, and the documented `/api/*` routes.

- [x] Implement loopback binding, static allowlist, maximum JSON body length, UTF-8 responses, safe errors and local-origin checks.
- [x] Select the first free local port starting at 8765, print the URL, optionally open the browser and support Ctrl+C shutdown.
- [x] Add a Windows launcher choosing `FACEID_PYTHON`, project `.venv`, this machine's configured PyCharm interpreter, then PATH.
- [x] After user approval, run HTTP tests for assets, JSON validation and blocked cross-origin requests.

### Task 3: Responsive single-page UI

**Files:** Create `HTML/index.html`, `HTML/css/style.css`, `HTML/js/app.js`, `HTML/js/face.js`, `HTML/js/snapshot.js`, `HTML/assets/logo.svg`.

**Interfaces:** Render solely from `/api/overview`, `/api/health`, interaction responses and the sanitized report snapshot; no fabricated live metrics.

- [x] Build a sidebar and accessible mobile navigation for overview, 1:N baseline, A, B, C, evaluation and reports.
- [x] Build the blue/teal dark visual system, responsive grids, loading/error/empty states, keyboard focus states and print layout.
- [x] Draw an original non-identifying animated wireframe face on Canvas; respect reduced motion and disconnect rendering when hidden.
- [x] Wire all controls to the local JSON API, show decision provenance, preserve user selections and disable duplicate actions while pending.
- [x] Embed only the existing synthetic evaluation snapshot for `file://` preview, clearly mark it offline, and export only sanitized report content.
- [x] After user approval, inspect desktop/mobile layouts and verify the full interaction sequence in a browser.

### Task 4: Verification and handoff

**Files:** Update `HTML/README.md` only if actual launch/verification details differ.

- [x] Before debugging permission, inspect only file contents and paths; do not execute Python or JavaScript.
- [x] After user approval, run `python -B -m unittest discover -s HTML/tests -v` from the project root using the configured interpreter.
- [x] After user approval, start `HTML/server.py --no-browser`, verify real browser navigation, state changes, errors, report download, and stop the temporary server.
- [x] Confirm no algorithm or existing result file was modified (git diff empty for `faceid/`, `results/`, `data/`, `app.py`, `main.py`); current CCKS calls are explicitly labelled from actual returned backend status.
- [x] Report exact launch instructions and distinguish verified behavior from remaining limitations in the final response.
