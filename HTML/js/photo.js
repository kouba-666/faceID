/* FaceID Access Lab · real photo and liveness studio */
(function () {
  'use strict';

  var ctx = null;
  var el = {};
  var PHOTO_IDS = [
    'view-photo', 'photo-engine-badge', 'photo-stat-profiles', 'photo-stat-match-threshold',
    'photo-stat-liveness-threshold', 'photo-stat-decision', 'photo-upload-panel', 'photo-camera-panel',
    'photo-file-input', 'photo-dropzone', 'photo-preview-wrap', 'photo-preview', 'photo-drop-empty',
    'photo-file-meta', 'photo-name', 'photo-upload-consent', 'photo-identify-btn', 'photo-enroll-btn',
    'photo-camera-frame', 'photo-camera-video', 'photo-camera-canvas', 'photo-camera-placeholder',
    'photo-camera-live-status', 'photo-camera-snapshot-wrap', 'photo-camera-snapshot',
    'photo-camera-prompt', 'photo-camera-title', 'photo-camera-hint', 'photo-camera-challenges',
    'photo-camera-progress-wrap', 'photo-camera-progress-fill', 'photo-camera-progress-text',
    'photo-camera-consent', 'photo-camera-start', 'photo-camera-retry', 'photo-camera-stop',
    'photo-camera-passed-actions', 'photo-camera-name', 'photo-camera-identify', 'photo-camera-enroll',
    'photo-result', 'photo-profiles-count', 'photo-profiles-list', 'photo-threshold-display',
    'photo-threshold'
  ];
  var CHALLENGE_NAMES = { blink: '眨眼', turn_left: '向左转头', turn_right: '向右转头', open_mouth: '张嘴' };
  var CHALLENGE_HINTS = {
    blink: '请自然眨眼一次，保持正脸位于取景框内。',
    turn_left: '请将头向画面左侧转动，再回正。',
    turn_right: '请将头向画面右侧转动，再回正。',
    open_mouth: '请将嘴张开，再自然闭合。'
  };

  var state = {
    online: false, initialized: false, activeView: 'overview', status: null, mode: 'upload',
    uploadBusy: false, threshold: 0.40, thresholdTouched: false, livenessThreshold: 0.55,
    profiles: [],
    upload: { dataUrl: null, file: null },
    camera: {
      stream: null, running: false, sessionId: null, challenges: [], completed: 0, total: 0,
      current: null, abort: false, passed: false, busy: false, snapshot: null, lastResult: null
    }
  };

  function $(id) { return document.getElementById(id); }
  function esc(value) {
    return String(value == null ? '' : value)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }
  function icon(name) { return '<svg class="icon" aria-hidden="true"><use href="#i-' + name + '"></use></svg>'; }
  function clamp(value, low, high) { return Math.max(low, Math.min(high, value)); }
  function sleep(ms) { return new Promise(function (resolve) { window.setTimeout(resolve, ms); }); }
  function scoreText(value) {
    return value === null || value === undefined || !Number.isFinite(Number(value)) ? '—' : Number(value).toFixed(4);
  }
  function thresholdText(value) { return Number(value).toFixed(2); }
  function bytesText(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(2) + ' MB';
  }
  function setBusy(button, busy) {
    if (!button) return;
    button.classList.toggle('is-busy', Boolean(busy));
    button.disabled = Boolean(busy);
  }
  function toast(message, type) { if (ctx) ctx.toast(message, type || 'info'); }

  function cacheElements() {
    PHOTO_IDS.forEach(function (id) { el[id] = $(id); });
    el.modeTabs = document.querySelectorAll('.photo-mode-tab');
  }

  function updateEngineBadge() {
    if (!el['photo-engine-badge']) return;
    var badge = el['photo-engine-badge'];
    if (!state.online) {
      badge.textContent = '本地服务离线 · 照片识别不可用';
      badge.className = 'tag tag-slate';
      return;
    }
    if (!state.status) {
      badge.textContent = '正在检查本地模型';
      badge.className = 'tag tag-neutral';
      return;
    }
    if (state.status.available) {
      badge.textContent = '真实引擎就绪 · ArcFace + 活体';
      badge.className = 'tag tag-success';
    } else {
      badge.textContent = '真实照片组件不可用';
      badge.className = 'tag tag-danger';
    }
  }

  function applyThreshold(value, touched) {
    var number = Number(value);
    if (!Number.isFinite(number)) number = 0.40;
    number = clamp(number, 0.25, 0.75);
    state.threshold = Math.round(number * 100) / 100;
    if (touched) state.thresholdTouched = true;
    if (el['photo-threshold']) el['photo-threshold'].value = state.threshold.toFixed(2);
    if (el['photo-threshold-display']) el['photo-threshold-display'].textContent = state.threshold.toFixed(2);
    if (el['photo-stat-match-threshold']) el['photo-stat-match-threshold'].textContent = state.threshold.toFixed(2);
  }

  function updatePhotoControls() {
    var onlineReady = state.online && state.status && state.status.available && !state.uploadBusy;
    var uploadReady = onlineReady && Boolean(state.upload.dataUrl) &&
      el['photo-upload-consent'] && el['photo-upload-consent'].checked;
    if (el['photo-identify-btn']) el['photo-identify-btn'].disabled = !uploadReady;
    if (el['photo-enroll-btn']) el['photo-enroll-btn'].disabled = !uploadReady;
    var camReady = state.online && state.status && state.status.available && !state.camera.busy;
    var consent = el['photo-camera-consent'] && el['photo-camera-consent'].checked;
    if (el['photo-camera-start']) el['photo-camera-start'].disabled = !(camReady && consent && !state.camera.running);
    if (el['photo-camera-retry']) el['photo-camera-retry'].disabled = !(camReady && consent);
    if (el['photo-camera-identify']) el['photo-camera-identify'].disabled = !(camReady && consent && state.camera.passed);
    if (el['photo-camera-enroll']) el['photo-camera-enroll'].disabled = !(camReady && consent && state.camera.passed);
  }

  function renderProfiles() {
    if (!el['photo-profiles-list']) return;
    var profiles = state.profiles || [];
    if (el['photo-profiles-count']) el['photo-profiles-count'].textContent = profiles.length + ' 个身份';
    if (el['photo-stat-profiles']) el['photo-stat-profiles'].textContent = String(profiles.length);
    if (!profiles.length) {
      el['photo-profiles-list'].innerHTML = '<div class="profiles-empty"><span class="profiles-empty-icon">' + icon('user') + '</span>' +
        '<div><strong>还没有注册真实身份</strong><p>上传一张正脸照片或完成摄像头动作活体，勾选授权后点击“注册 / 追加到身份库”。</p></div></div>';
      return;
    }
    el['photo-profiles-list'].innerHTML = profiles.map(function (profile, index) {
      var initial = Array.from(String(profile.name || '我'))[0] || '我';
      var hue = (index * 47 + 182) % 360;
      var level = profile.liveness_level === 'camera' ? '动作活体注册' : '单图活体注册';
      return '<div class="profile-card">' +
        '<span class="profile-avatar" style="--avatar-hue:' + hue + '">' + esc(initial) + '</span>' +
        '<div class="profile-copy"><strong>' + esc(profile.name) + '</strong><small>' + esc(profile.samples) + ' 个样本 · ' + level + '</small></div>' +
        '<button type="button" class="icon-btn profile-delete" data-delete-profile="' + esc(profile.id) + '" data-profile-name="' + esc(profile.name) + '" title="删除 ' + esc(profile.name) + '" aria-label="删除身份 ' + esc(profile.name) + '">' + icon('trash') + '</button></div>';
    }).join('');
  }

  async function loadStatus(silent) {
    if (!state.online) { updateEngineBadge(); updatePhotoControls(); return; }
    updateEngineBadge();
    try {
      var data = await ctx.api('/api/photo/status');
      state.status = data;
      state.profiles = data.profiles || [];
      state.livenessThreshold = data.thresholds.liveness;
      if (el['photo-stat-liveness-threshold']) el['photo-stat-liveness-threshold'].textContent = thresholdText(state.livenessThreshold);
      if (!state.thresholdTouched) applyThreshold(data.thresholds.match, false);
      renderProfiles();
      updateEngineBadge();
      updatePhotoControls();
      if (!data.available && !silent) {
        toast('真实照片组件不可用：' + ((data.backend && data.backend.error) || '请检查模型与依赖。'), 'error');
      }
      if (data.store_warning) toast(data.store_warning, 'info');
    } catch (error) {
      updateEngineBadge();
      updatePhotoControls();
      if (!silent) ctx.handleError(error);
    }
  }

  function updateStatusFromList(payload) {
    if (!state.status) return;
    if (Array.isArray(payload.profiles)) state.profiles = payload.profiles;
    if (payload.profiles_count !== undefined) state.status.profiles_count = payload.profiles_count;
    state.status.profiles = state.profiles;
    renderProfiles();
    updatePhotoControls();
  }

  function setOnline(online) {
    var next = Boolean(online);
    if (state.online === next) {
      if (next && state.initialized && !state.status) loadStatus(false);
      updateEngineBadge();
      updatePhotoControls();
      return;
    }
    state.online = next;
    if (!next) {
      if (state.camera.running || state.camera.stream) { stopCamera(true); resetCameraInitial(); }
      updateEngineBadge();
      updatePhotoControls();
      return;
    }
    updateEngineBadge();
    updatePhotoControls();
    if (state.initialized && !state.status) loadStatus(false);
  }

  function onViewChange(view) {
    state.activeView = view;
    if (view === 'photo') {
      if (state.online && !state.status) loadStatus(false);
      updateEngineBadge();
      updatePhotoControls();
    } else if (state.camera.running || state.camera.stream) {
      stopCamera(true);
      resetCameraInitial();
    }
  }

  /* -------------------------------------------------------------- upload flow */
  function showUploadPreview(file, dataUrl) {
    state.upload.file = file;
    state.upload.dataUrl = dataUrl;
    el['photo-preview'].src = dataUrl;
    el['photo-preview-wrap'].hidden = false;
    el['photo-drop-empty'].hidden = true;
    el['photo-dropzone'].classList.add('has-preview');
    el['photo-file-meta'].innerHTML = '<span class="file-name">' + esc(file.name) + '</span><span>' + esc(file.type || 'image') + ' · ' + bytesText(file.size) + '</span><em>点击可更换</em>';
  }

  function handlePhotoFile(file) {
    if (!file) return;
    var allowed = ['image/jpeg', 'image/png', 'image/webp'];
    if (allowed.indexOf(String(file.type || '').toLowerCase()) < 0) {
      toast('仅支持 JPG、PNG 或 WebP 图片。', 'error');
      return;
    }
    if (file.size > 8 * 1024 * 1024) {
      toast('照片超过 8 MB，请选择更小的图片。', 'error');
      return;
    }
    var reader = new FileReader();
    reader.onload = function () {
      if (typeof reader.result !== 'string') { toast('读取照片失败，请重试。', 'error'); return; }
      showUploadPreview(file, reader.result);
      renderPhotoEmpty();
      updatePhotoControls();
    };
    reader.onerror = function () { toast('读取照片失败，请重新选择。', 'error'); };
    reader.readAsDataURL(file);
  }

  function buildAnalyzeResultLoading(action) {
    el['photo-result'].innerHTML = '<div class="photo-loading"><span class="spinner"></span><div><strong>' +
      (action === 'enroll' ? '正在执行活体检测并注册身份…' : '正在执行活体检测与真实特征比对…') +
      '</strong><small>首次加载 ArcFace 模型可能需要一点时间；照片只在本机处理。</small></div></div>';
  }

  function renderPhotoError(message, title) {
    el['photo-result'].innerHTML = '<div class="photo-result-card is-error"><div class="photo-result-banner is-danger">' +
      '<span class="photo-result-icon">' + icon('alert') + '</span><div><span class="result-kicker">REQUEST FAILED</span><h3>' + esc(title || '本次请求未完成') + '</h3><p>' + esc(message || '请稍后重试。') + '</p></div></div></div>';
  }

  async function runUploadAction(action) {
    if (state.uploadBusy || !state.online) return;
    if (!state.upload.dataUrl) { toast('请先选择一张照片。', 'error'); return; }
    if (!el['photo-upload-consent'].checked) { toast('请先勾选同意本机处理照片与特征。', 'error'); return; }
    var button = action === 'enroll' ? el['photo-enroll-btn'] : el['photo-identify-btn'];
    var name = el['photo-name'].value.trim();
    if (action === 'enroll' && !name) { toast('请输入用于注册的身份昵称。', 'error'); el['photo-name'].focus(); return; }
    state.uploadBusy = true;
    setBusy(button, true);
    updatePhotoControls();
    buildAnalyzeResultLoading(action);
    var body = { consent: true, image_data_url: state.upload.dataUrl };
    if (action === 'enroll') body.name = name;
    if (action === 'identify') body.threshold = state.threshold;
    try {
      var result = await ctx.api(action === 'enroll' ? '/api/photo/enroll' : '/api/photo/identify', { method: 'POST', body: body });
      if (result.profiles) updateStatusFromList(result);
      renderPhotoResult(result, action);
    } catch (error) {
      renderPhotoError(error.message || '请求失败，请稍后重试。');
      ctx.handleError(error);
    } finally {
      state.uploadBusy = false;
      setBusy(button, false);
      updatePhotoControls();
    }
  }

  /* -------------------------------------------------------------- result render */
  function renderPhotoEmpty() {
    if (!el['photo-result']) return;
    el['photo-result'].innerHTML = '<div class="empty-state photo-empty"><div class="empty-visual teal">' + icon('sparkles') + '</div>' +
      '<h3>等待真实照片或实时活体</h3><p>在左侧选择一张正脸照片，或开启摄像头完成随机动作活体。结果会明确区分单图被动活体、摄像头动作活体与身份匹配状态。</p></div>';
  }

  function renderLivenessCard(liveness) {
    if (!liveness) return '';
    var score = liveness.real_score;
    var passed = Boolean(liveness.passed);
    var threshold = Number(liveness.threshold || state.livenessThreshold);
    var pct = score === null || score === undefined ? 0 : clamp(Number(score) * 100, 0, 100);
    var thPct = clamp(threshold * 100, 0, 100);
    var camera = liveness.mode === 'camera';
    var label = camera ? '摄像头动作活体' : '单图被动活体';
    var scoreLabel = score === null || score === undefined ? '—' : scoreText(score);
    var badge = passed ? (camera ? '动作活体通过' : '单图活体通过') : (score === null || score === undefined ? '未取得分数' : '未通过');
    var extra = camera
      ? '<span>已完成 ' + esc(liveness.challenges_passed || (liveness.challenges ? liveness.challenges.length : state.camera.total)) + ' 个随机动作</span>'
      : '<span>单张图片只能做被动反欺骗判断，不能替代摄像头动作活体</span>';
    return '<div class="photo-liveness-card ' + (passed ? 'is-pass' : 'is-fail') + '">' +
      '<div class="photo-liveness-head"><div><span class="result-kicker">LIVENESS CHECK</span><strong>' + label + '</strong></div>' +
      '<span class="decision-badge ' + (passed ? 'is-accept' : 'is-deny') + '">' + badge + '</span></div>' +
      '<div class="photo-liveness-score"><span>被动活体分数</span><strong>' + scoreLabel + '</strong><small>阈值 ' + thresholdText(threshold) + '</small></div>' +
      '<div class="photo-liveness-track"><div class="photo-liveness-fill" style="width:' + pct.toFixed(1) + '%"></div><i style="left:' + thPct.toFixed(1) + '%"></i></div>' +
      '<div class="photo-liveness-extra">' + extra + '<span>人脸质量 ' + (liveness.capture_quality === null || liveness.capture_quality === undefined ? '—' : Math.round(Number(liveness.capture_quality) * 100) + '%') + '</span></div>' +
      '</div>';
  }

  function renderMatchCandidates(matches, threshold) {
    if (!matches || !matches.length) return '';
    var thPct = clamp(Number(threshold) * 100, 0, 100);
    var rows = matches.map(function (match, index) {
      var pct = clamp(Number(match.score) * 100, 0, 100);
      return '<div class="photo-match-row ' + (match.is_top ? 'is-top' : '') + '">' +
        '<span class="photo-match-rank">' + String(index + 1).padStart(2, '0') + '</span>' +
        '<span class="photo-match-name">' + esc(match.name) + '</span>' +
        '<div class="photo-match-track"><div class="photo-match-fill" style="width:' + pct.toFixed(1) + '%"></div><i style="left:' + thPct.toFixed(1) + '%"></i></div>' +
        '<span class="photo-match-score">' + scoreText(match.score) + '</span></div>';
    }).join('');
    return '<div class="photo-result-section"><div class="photo-section-title"><h4>候选身份排名</h4><span>竖线为阈值 ' + thresholdText(threshold) + '</span></div><div class="photo-match-list">' + rows + '</div></div>';
  }

  function livenessFootnote(liveness) {
    if (!liveness) return '';
    if (liveness.mode === 'camera') return '本次识别使用了摄像头随机动作活体结果，活体会话已经一次性使用。';
    return '本次使用单图被动活体；如需更强活体保障，请切换到“实时摄像头”完成随机动作挑战。';
  }

  function renderPhotoResult(result, action) {
    if (!el['photo-result'] || !result) return;
    var status = String(result.status || '');
    var html = '';
    if (status === 'matched' || status === 'unknown') {
      var top = result.top_candidate || (result.matches && result.matches[0]);
      var matchedName = result.matched_profile ? result.matched_profile.name : (top ? top.name : '未匹配');
      var score = result.score !== undefined ? Number(result.score) : (top ? Number(top.score) : 0);
      var threshold = Number(result.threshold);
      var pct = clamp(score * 100, 0, 100);
      var thPct = clamp(threshold * 100, 0, 100);
      var marginNote = result.margin === null || result.margin === undefined
        ? '当前身份库只有 1 个身份，仅按 Top-1 阈值判定'
        : 'Top-1 领先第二候选 ' + Number(result.margin).toFixed(4) + '（要求 ≥ 0.05）';
      html += '<div class="photo-result-card">' +
        '<div class="photo-match-hero ' + (status === 'matched' ? 'is-matched' : 'is-unknown') + '">' +
          '<span class="photo-result-icon">' + icon(status === 'matched' ? 'check' : 'search') + '</span>' +
          '<div class="photo-match-copy"><span class="result-kicker">' + (status === 'matched' ? 'IDENTITY MATCH' : 'NO RELIABLE MATCH') + '</span>' +
            '<span class="photo-result-name">' + esc(matchedName) + '</span>' +
            '<p>' + esc(result.message || '') + '</p></div>' +
          '<span class="decision-badge ' + (status === 'matched' ? 'is-accept' : 'is-deny') + '">' + (status === 'matched' ? '匹配通过' : '未匹配') + '</span>' +
        '</div>' +
        renderLivenessCard(result.liveness) +
        '<div class="photo-score-box"><div class="photo-score-head"><span>' + (status === 'matched' ? '与 ' + esc(matchedName) + ' 的余弦相似度' : '最高候选相似度') + '</span><strong>' + scoreText(score) + '</strong></div>' +
          '<div class="photo-score-track"><div class="photo-score-fill ' + (status === 'matched' ? '' : 'is-deny') + '" style="width:' + pct.toFixed(1) + '%"></div><i style="left:' + thPct.toFixed(1) + '%"></i></div>' +
          '<div class="photo-score-scale"><span>0.00</span><span>阈值 ' + thresholdText(threshold) + '</span><span>1.00</span></div>' +
          '<div class="photo-margin-note">' + esc(marginNote) + '</div></div>' +
        renderMatchCandidates(result.matches, threshold) +
        '<div class="photo-result-footnote">' + icon('info') + '<span>' + esc(livenessFootnote(result.liveness)) + '</span></div>' +
      '</div>';
    } else if (status === 'enrolled' || status === 'updated') {
      var profile = result.profile || {};
      var levelLabel = profile.liveness_level === 'camera' ? '动作活体注册' : '单图活体注册';
      html += '<div class="photo-result-card">' +
        '<div class="photo-match-hero is-enrolled">' +
          '<span class="photo-result-icon">' + icon('user') + '</span>' +
          '<div class="photo-match-copy"><span class="result-kicker">LOCAL IDENTITY VAULT</span>' +
            '<span class="photo-result-name">' + esc(profile.name || '') + '</span>' +
            '<p>' + esc(result.message || '') + '</p></div>' +
          '<span class="decision-badge is-accept">' + (status === 'updated' ? '已追加样本' : '已注册') + '</span>' +
        '</div>' +
        renderLivenessCard(result.liveness) +
        '<div class="photo-enroll-meta"><span><small>已保存样本</small><strong>' + esc(profile.samples || 1) + ' 份</strong></span>' +
          '<span><small>注册方式</small><strong>' + levelLabel + '</strong></span>' +
          '<span><small>存储范围</small><strong>昵称 + 512 维特征</strong></span></div>' +
        '<div class="photo-result-footnote">' + icon('shield') + '<span>原图未保存。现在可以切换到“识别”流程，上传另一张不同的正脸照片验证本人匹配效果。</span></div>' +
      '</div>';
    } else if (status === 'no_profiles') {
      html += '<div class="photo-result-card"><div class="photo-result-banner is-info">' +
        '<span class="photo-result-icon">' + icon('user') + '</span><div><span class="result-kicker">NO REAL PROFILES YET</span><h3>还没有注册真实身份</h3><p>' + esc(result.message || '') + '</p></div></div>' +
        renderLivenessCard(result.liveness) +
        '<div class="photo-result-footnote">' + icon('arrow') + '<span>在左侧填写昵称、勾选授权后点击“注册 / 追加到身份库”，完成真实身份建档。</span></div></div>';
    } else {
      var danger = status === 'liveness_failed';
      var titleMap = {
        no_face: '未检测到清晰人脸', multiple_faces: '检测到多张人脸', liveness_failed: '活体检测未通过',
        low_quality: '人脸质量偏低'
      };
      html += '<div class="photo-result-card"><div class="photo-result-banner ' + (danger ? 'is-danger' : 'is-warn') + '">' +
        '<span class="photo-result-icon">' + icon(danger ? 'shield' : 'alert') + '</span>' +
        '<div><span class="result-kicker">CHECK NOT PASSED</span><h3>' + esc(titleMap[status] || '本次照片未通过校验') + '</h3><p>' + esc(result.message || '') + '</p></div></div>' +
        renderLivenessCard(result.liveness) +
        '<div class="photo-result-footnote">' + icon('info') + '<span>未通过校验的照片不会进入特征比对，也不会被保存。</span></div></div>';
    }
    el['photo-result'].innerHTML = html;
  }

  /* ----------------------------------------------------------- camera liveness */
  var CAMERA_DEFAULT_TITLE = '准备开始随机动作活体';
  var CAMERA_DEFAULT_HINT = '将进行 3 个随机动作：眨眼 / 转头 / 张嘴。请保持整张脸位于取景框内。';

  function setCameraPlaceholder(title, text) {
    if (!el['photo-camera-placeholder']) return;
    var strong = el['photo-camera-placeholder'].querySelector('strong');
    var p = el['photo-camera-placeholder'].querySelector('p');
    if (strong) strong.textContent = title;
    if (p) p.textContent = text;
  }

  function setPrompt(title, hint, tone) {
    if (el['photo-camera-title']) el['photo-camera-title'].textContent = title;
    if (el['photo-camera-hint']) el['photo-camera-hint'].textContent = hint;
    if (el['photo-camera-prompt']) el['photo-camera-prompt'].className = 'camera-prompt-card' + (tone ? ' ' + tone : '');
  }

  function renderCameraProgress(res) {
    var challenges = res.challenges || state.camera.challenges || [];
    if (challenges.length) state.camera.challenges = challenges;
    var total = Number(res.total_challenges || state.camera.total || challenges.length) || 0;
    var completed = Number(res.completed_challenges || 0);
    var current = res.current_challenge || null;
    var done = Boolean(res.done);
    var passed = res.status === 'passed';
    state.camera.total = total;
    state.camera.completed = completed;
    state.camera.current = current;
    if (el['photo-camera-challenges']) {
      el['photo-camera-challenges'].hidden = false;
      el['photo-camera-challenges'].innerHTML = challenges.map(function (code, index) {
        var cls = '';
        if (index < completed || (done && passed)) cls = ' is-done';
        else if (done && !passed && index === completed) cls = ' is-failed';
        else if (!done && code === current) cls = ' is-active';
        return '<span class="challenge-chip' + cls + '"><i>' + (index + 1) + '</i>' + esc(CHALLENGE_NAMES[code] || code) + '</span>';
      }).join('');
    }
    if (el['photo-camera-progress-wrap']) {
      el['photo-camera-progress-wrap'].hidden = false;
      var ratio = total > 0 ? clamp(completed / total, 0, 1) : 0;
      if (el['photo-camera-progress-fill']) el['photo-camera-progress-fill'].style.width = (ratio * 100).toFixed(1) + '%';
      if (el['photo-camera-progress-text']) el['photo-camera-progress-text'].textContent = completed + ' / ' + total;
    }
  }

  function updateCameraPrompt(res) {
    if (!res || res.done) return;
    if (res.face_count === 0) {
      setPrompt('未检测到人脸', '请将整张脸移入取景框中央，并保持光线充足。', 'is-warning');
    } else if (res.face_count !== null && res.face_count !== undefined && res.face_count > 1) {
      setPrompt('画面中只能有一人', '请确保画面中只有你的脸，其他人暂时离开。', 'is-warning');
    } else {
      var code = res.current_challenge;
      setPrompt(res.current_label || CHALLENGE_NAMES[code] || '请保持正脸', CHALLENGE_HINTS[code] || '请跟随屏幕提示完成动作。', '');
    }
  }

  function stopStream() {
    state.camera.abort = true;
    if (state.camera.stream) {
      try { state.camera.stream.getTracks().forEach(function (track) { track.stop(); }); } catch (error) { /* ignored */ }
      state.camera.stream = null;
    }
    var video = el['photo-camera-video'];
    if (video) {
      try { video.pause(); } catch (error) { /* ignored */ }
      try { video.srcObject = null; } catch (error) { /* ignored */ }
    }
    state.camera.running = false;
  }

  function stopCamera(showPlaceholder) {
    stopStream();
    if (el['photo-camera-live-status']) el['photo-camera-live-status'].hidden = true;
    if (el['photo-camera-stop']) el['photo-camera-stop'].hidden = true;
    if (showPlaceholder) {
      if (el['photo-camera-placeholder']) {
        setCameraPlaceholder('摄像头已停止', '点击下方按钮可重新开启摄像头活体检测。');
        el['photo-camera-placeholder'].hidden = false;
      }
      if (el['photo-camera-snapshot-wrap']) el['photo-camera-snapshot-wrap'].hidden = true;
    }
    updatePhotoControls();
  }

  function resetCameraInitial() {
    stopStream();
    state.camera.sessionId = null;
    state.camera.challenges = [];
    state.camera.completed = 0;
    state.camera.total = 0;
    state.camera.current = null;
    state.camera.passed = false;
    state.camera.busy = false;
    state.camera.snapshot = null;
    state.camera.lastResult = null;
    if (el['photo-camera-snapshot-wrap']) el['photo-camera-snapshot-wrap'].hidden = true;
    if (el['photo-camera-snapshot']) el['photo-camera-snapshot'].removeAttribute('src');
    if (el['photo-camera-live-status']) el['photo-camera-live-status'].hidden = true;
    if (el['photo-camera-passed-actions']) el['photo-camera-passed-actions'].hidden = true;
    if (el['photo-camera-challenges']) { el['photo-camera-challenges'].hidden = true; el['photo-camera-challenges'].innerHTML = ''; }
    if (el['photo-camera-progress-wrap']) el['photo-camera-progress-wrap'].hidden = true;
    if (el['photo-camera-placeholder']) {
      setCameraPlaceholder('摄像头未开启', '点击下方按钮并允许浏览器使用摄像头。视频帧只发送到本机 127.0.0.1 服务。');
      el['photo-camera-placeholder'].hidden = false;
    }
    if (el['photo-camera-start']) { el['photo-camera-start'].hidden = false; el['photo-camera-start'].classList.remove('is-busy'); }
    if (el['photo-camera-retry']) el['photo-camera-retry'].hidden = true;
    if (el['photo-camera-stop']) el['photo-camera-stop'].hidden = true;
    setPrompt(CAMERA_DEFAULT_TITLE, CAMERA_DEFAULT_HINT, '');
    updatePhotoControls();
  }

  function cameraErrorMessage(error) {
    var name = error && error.name;
    if (name === 'NotAllowedError' || name === 'SecurityError') return '摄像头权限被拒绝。请点击地址栏旁的摄像头图标允许访问后重试。';
    if (name === 'NotFoundError' || name === 'DevicesNotFoundError') return '没有检测到可用摄像头，请连接摄像头后重试。';
    if (name === 'NotReadableError' || name === 'TrackStartError') return '摄像头正被其他程序占用，请关闭占用摄像头的程序后重试。';
    if (name === 'OverconstrainedError') return '摄像头不支持当前取景参数，请重试。';
    if (error && error.message && error.message.indexOf('页面已离开') >= 0) return '页面已经离开照片识别，摄像头已停止。';
    return (error && error.message) || '无法开启摄像头，请检查设备与权限。';
  }

  function captureCameraFrame() {
    var video = el['photo-camera-video'];
    var canvas = el['photo-camera-canvas'];
    if (!video || !canvas || !video.videoWidth || !video.videoHeight) return null;
    var sourceWidth = video.videoWidth;
    var sourceHeight = video.videoHeight;
    var scale = Math.min(1, 480 / Math.max(sourceWidth, sourceHeight));
    var width = Math.max(120, Math.round(sourceWidth * scale));
    var height = Math.max(120, Math.round(sourceHeight * scale));
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    var context = canvas.getContext('2d');
    if (!context) return null;
    context.drawImage(video, 0, 0, width, height);
    try { return canvas.toDataURL('image/jpeg', 0.72); } catch (error) { return null; }
  }

  async function livenessLoop(sessionId) {
    var startedPerf = window.performance ? window.performance.now() : Date.now();
    function elapsed() {
      return Math.max(0, Math.round((window.performance ? window.performance.now() : Date.now()) - startedPerf));
    }
    while (state.camera.running && !state.camera.abort && state.camera.sessionId === sessionId) {
      var batch = [];
      for (var i = 0; i < 4; i += 1) {
        if (!state.camera.running || state.camera.abort) return;
        var frameUrl = captureCameraFrame();
        if (frameUrl) batch.push({ timestamp_ms: elapsed(), image_data_url: frameUrl });
        await sleep(170);
      }
      if (!batch.length) { await sleep(90); continue; }
      var payload;
      try {
        payload = await ctx.api('/api/photo/liveness/frames', { method: 'POST', body: { session_id: sessionId, frames: batch } });
      } catch (error) {
        ctx.handleError(error);
        if (state.online && state.camera.sessionId === sessionId) {
          stopStream();
          handleCameraFailed({ status: 'failed', message: error.message || '活体会话请求失败，请重新开始。' });
        }
        return;
      }
      if (state.camera.sessionId !== sessionId || !state.camera.running || state.camera.abort) return;
      state.camera.lastResult = payload;
      renderCameraProgress(payload);
      if (payload.done) {
        if (payload.status === 'passed') handleCameraPassed(payload);
        else handleCameraFailed(payload);
        return;
      }
      updateCameraPrompt(payload);
      await sleep(45);
    }
  }

  function handleCameraPassed(payload) {
    var snapshot = captureCameraFrame();
    state.camera.running = false;
    state.camera.passed = true;
    state.camera.busy = false;
    state.camera.snapshot = snapshot;
    stopStream();
    if (snapshot) {
      el['photo-camera-snapshot'].src = snapshot;
      el['photo-camera-snapshot-wrap'].hidden = false;
    }
    if (el['photo-camera-placeholder']) el['photo-camera-placeholder'].hidden = true;
    if (el['photo-camera-live-status']) el['photo-camera-live-status'].hidden = true;
    if (el['photo-camera-start']) el['photo-camera-start'].hidden = true;
    if (el['photo-camera-stop']) el['photo-camera-stop'].hidden = true;
    if (el['photo-camera-retry']) el['photo-camera-retry'].hidden = false;
    if (el['photo-camera-passed-actions']) el['photo-camera-passed-actions'].hidden = false;
    renderCameraProgress(payload);
    setPrompt('动作活体通过', '已完成全部随机动作。选择“识别本次活体”，或填写昵称后注册；本次结果仅能使用一次。', 'is-success');
    if (!String(el['photo-camera-name'].value || '').trim()) el['photo-camera-name'].value = '我';
    updatePhotoControls();
  }

  function handleCameraFailed(payload) {
    state.camera.running = false;
    state.camera.passed = false;
    state.camera.busy = false;
    state.camera.sessionId = null;
    stopStream();
    if (el['photo-camera-live-status']) el['photo-camera-live-status'].hidden = true;
    if (el['photo-camera-stop']) el['photo-camera-stop'].hidden = true;
    if (el['photo-camera-start']) el['photo-camera-start'].hidden = true;
    if (el['photo-camera-retry']) el['photo-camera-retry'].hidden = false;
    if (el['photo-camera-passed-actions']) el['photo-camera-passed-actions'].hidden = true;
    if (el['photo-camera-snapshot-wrap']) el['photo-camera-snapshot-wrap'].hidden = true;
    if (el['photo-camera-placeholder']) {
      setCameraPlaceholder('活体检测未通过', payload.message || '请重新开始并跟随提示完成动作。');
      el['photo-camera-placeholder'].hidden = false;
    }
    setPrompt('活体检测未通过', payload.message || '请重新开始并跟随提示完成动作。', 'is-error');
    updatePhotoControls();
  }

  async function startCameraLiveness() {
    if (!state.online || state.camera.busy || state.camera.running) return;
    if (!state.status || !state.status.available) { toast('真实照片组件尚未就绪。', 'error'); return; }
    if (!el['photo-camera-consent'].checked) { toast('请先勾选同意本机摄像头活体检测。', 'error'); return; }
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      setPrompt('当前浏览器不支持摄像头', '请使用最新版 Edge 或 Chrome，并通过 http://127.0.0.1:8765/ 访问。', 'is-error');
      toast('当前浏览器无法访问摄像头接口。', 'error');
      return;
    }
    state.camera.busy = true;
    state.camera.abort = false;
    setBusy(el['photo-camera-start'], true);
    if (el['photo-camera-start']) el['photo-camera-start'].hidden = false;
    if (el['photo-camera-retry']) el['photo-camera-retry'].hidden = true;
    if (el['photo-camera-stop']) el['photo-camera-stop'].hidden = true;
    if (el['photo-camera-passed-actions']) el['photo-camera-passed-actions'].hidden = true;
    if (el['photo-camera-snapshot-wrap']) el['photo-camera-snapshot-wrap'].hidden = true;
    if (el['photo-camera-challenges']) el['photo-camera-challenges'].hidden = true;
    if (el['photo-camera-progress-wrap']) el['photo-camera-progress-wrap'].hidden = true;
    if (el['photo-camera-placeholder']) {
      setCameraPlaceholder('正在请求摄像头…', '请在浏览器弹窗中允许使用摄像头。');
      el['photo-camera-placeholder'].hidden = false;
    }
    setPrompt('正在准备摄像头', '请允许浏览器访问摄像头，随后开始随机动作活体。', '');
    updatePhotoControls();
    var stream = null;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 24, max: 30 } }
      });
      if (!state.online || state.activeView !== 'photo') {
        stream.getTracks().forEach(function (track) { track.stop(); });
        throw new Error('页面已离开照片识别');
      }
      state.camera.stream = stream;
      var video = el['photo-camera-video'];
      video.muted = true;
      video.srcObject = stream;
      await new Promise(function (resolve, reject) {
        var done = false;
        var timer = null;
        function cleanup() {
          video.removeEventListener('loadedmetadata', ready);
          video.removeEventListener('canplay', ready);
          if (timer) window.clearTimeout(timer);
        }
        function ready() {
          if (done) return;
          done = true;
          cleanup();
          video.play().then(resolve).catch(function () { resolve(); });
        }
        function fail() {
          if (done) return;
          done = true;
          cleanup();
          reject(new Error('摄像头画面加载超时'));
        }
        if (video.readyState >= 2) { ready(); return; }
        video.addEventListener('loadedmetadata', ready);
        video.addEventListener('canplay', ready);
        timer = window.setTimeout(fail, 5000);
      });
      await sleep(160);
      var started = await ctx.api('/api/photo/liveness/start', { method: 'POST', body: { consent: true } });
      state.camera.sessionId = started.session_id;
      state.camera.challenges = started.challenges || [];
      state.camera.total = started.total_challenges || state.camera.challenges.length;
      state.camera.completed = 0;
      state.camera.current = started.current_challenge || null;
      state.camera.passed = false;
      state.camera.abort = false;
      state.camera.running = true;
      state.camera.busy = false;
      if (el['photo-camera-placeholder']) el['photo-camera-placeholder'].hidden = true;
      if (el['photo-camera-live-status']) el['photo-camera-live-status'].hidden = false;
      if (el['photo-camera-start']) el['photo-camera-start'].hidden = true;
      if (el['photo-camera-stop']) el['photo-camera-stop'].hidden = false;
      renderCameraProgress({
        challenges: state.camera.challenges, total_challenges: state.camera.total,
        completed_challenges: 0, current_challenge: state.camera.current, done: false, status: 'in_progress'
      });
      updateCameraPrompt({ done: false, current_challenge: state.camera.current, current_label: started.current_label, face_count: 1 });
      setBusy(el['photo-camera-start'], false);
      updatePhotoControls();
      livenessLoop(state.camera.sessionId);
    } catch (error) {
      if (stream) {
        try { stream.getTracks().forEach(function (track) { track.stop(); }); } catch (cleanupError) { /* ignored */ }
      }
      state.camera.busy = false;
      state.camera.running = false;
      state.camera.sessionId = null;
      stopStream();
      setBusy(el['photo-camera-start'], false);
      var deviceError = error && ['NotAllowedError', 'SecurityError', 'NotFoundError', 'DevicesNotFoundError', 'NotReadableError', 'TrackStartError', 'OverconstrainedError'].indexOf(error.name) >= 0;
      if (deviceError || (error && error.message && (error.message.indexOf('画面加载超时') >= 0 || error.message.indexOf('页面已离开') >= 0))) {
        if (error.message.indexOf('页面已离开') < 0) toast(cameraErrorMessage(error), 'error');
        if (state.online) {
          if (el['photo-camera-placeholder']) { setCameraPlaceholder('无法开启摄像头', cameraErrorMessage(error)); el['photo-camera-placeholder'].hidden = false; }
          if (el['photo-camera-start']) el['photo-camera-start'].hidden = true;
          if (el['photo-camera-retry']) el['photo-camera-retry'].hidden = false;
          if (el['photo-camera-stop']) el['photo-camera-stop'].hidden = true;
          setPrompt('活体检测未开始', '请检查摄像头权限与设备后点击“重新检测”。', 'is-error');
        }
      } else {
        if (state.online) {
          if (el['photo-camera-placeholder']) { setCameraPlaceholder('无法开始活体', error.message || '请点击“重新检测”重试。'); el['photo-camera-placeholder'].hidden = false; }
          if (el['photo-camera-start']) el['photo-camera-start'].hidden = true;
          if (el['photo-camera-retry']) el['photo-camera-retry'].hidden = false;
          if (el['photo-camera-stop']) el['photo-camera-stop'].hidden = true;
          setPrompt('活体检测未开始', '请检查本地服务状态后点击“重新检测”。', 'is-error');
        }
        ctx.handleError(error);
      }
      updatePhotoControls();
    }
  }

  function cancelCamera() {
    stopStream();
    state.camera.sessionId = null;
    resetCameraInitial();
    toast('摄像头已停止。', 'info');
  }

  async function cameraCommit(action) {
    if (state.camera.busy || !state.camera.passed || !state.camera.sessionId || !state.online) return;
    if (!el['photo-camera-consent'].checked) { toast('请保持勾选同意本机活体与特征处理。', 'error'); return; }
    var actionButton = action === 'enroll' ? el['photo-camera-enroll'] : el['photo-camera-identify'];
    var name = el['photo-camera-name'].value.trim();
    if (action === 'enroll' && !name) { toast('请输入注册昵称。', 'error'); el['photo-camera-name'].focus(); return; }
    state.camera.busy = true;
    setBusy(actionButton, true);
    updatePhotoControls();
    buildAnalyzeResultLoading(action);
    var body = { consent: true, liveness_session_id: state.camera.sessionId };
    if (action === 'enroll') body.name = name;
    else body.threshold = state.threshold;
    try {
      var result = await ctx.api(action === 'enroll' ? '/api/photo/enroll' : '/api/photo/identify', { method: 'POST', body: body });
      if (result.profiles) updateStatusFromList(result);
      renderPhotoResult(result, action);
      var consumed = action === 'enroll' ? Boolean(result.passed) : result.status !== 'no_profiles';
      if (consumed) {
        state.camera.passed = false;
        state.camera.sessionId = null;
        if (el['photo-camera-passed-actions']) el['photo-camera-passed-actions'].hidden = true;
        setPrompt('本次活体结果已使用', '如需再次识别或注册，请点击“重新检测”完成新的随机动作。', 'is-success');
      }
    } catch (error) {
      renderPhotoError(error.message || '本次活体结果无法使用，请重新检测。');
      ctx.handleError(error);
    } finally {
      state.camera.busy = false;
      setBusy(actionButton, false);
      updatePhotoControls();
    }
  }

  /* ------------------------------------------------------------- profiles UI */
  async function deleteProfile(button) {
    if (!button || state.uploadBusy || state.camera.busy) return;
    var id = button.getAttribute('data-delete-profile');
    var name = button.getAttribute('data-profile-name') || '该身份';
    var confirmed = await ctx.askConfirm({
      title: '删除身份「' + name + '」？',
      message: '这会从本机身份库删除该昵称的全部特征样本，删除后不可恢复。原始照片从未保存。',
      confirmLabel: '确认删除'
    });
    if (!confirmed) return;
    try {
      var result = await ctx.api('/api/photo/delete', { method: 'POST', body: { profile_id: id } });
      updateStatusFromList(result);
      renderPhotoEmpty();
      toast(result.message || '已删除身份。', 'success');
    } catch (error) { ctx.handleError(error); }
  }

  function switchPhotoMode(mode) {
    if (mode !== 'upload' && mode !== 'camera') return;
    if (state.mode === mode) return;
    if (state.camera.running || state.camera.stream) { stopCamera(false); resetCameraInitial(); }
    state.mode = mode;
    for (var i = 0; i < el.modeTabs.length; i += 1) {
      var active = el.modeTabs[i].getAttribute('data-photo-mode') === mode;
      el.modeTabs[i].classList.toggle('is-active', active);
      el.modeTabs[i].setAttribute('aria-selected', active ? 'true' : 'false');
    }
    if (el['photo-upload-panel']) el['photo-upload-panel'].hidden = mode !== 'upload';
    if (el['photo-camera-panel']) el['photo-camera-panel'].hidden = mode !== 'camera';
    updatePhotoControls();
  }

  /* -------------------------------------------------------------- event wiring */
  function bindEvents() {
    var dropzone = el['photo-dropzone'];
    if (dropzone) {
      dropzone.addEventListener('click', function () { el['photo-file-input'].click(); });
      dropzone.addEventListener('keydown', function (event) {
        if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); el['photo-file-input'].click(); }
      });
      ['dragenter', 'dragover'].forEach(function (name) {
        dropzone.addEventListener(name, function (event) { event.preventDefault(); dropzone.classList.add('is-dragover'); });
      });
      ['dragleave', 'drop'].forEach(function (name) {
        dropzone.addEventListener(name, function (event) { event.preventDefault(); dropzone.classList.remove('is-dragover'); });
      });
      dropzone.addEventListener('drop', function (event) {
        var files = event.dataTransfer && event.dataTransfer.files;
        if (files && files.length) handlePhotoFile(files[0]);
      });
    }
    if (el['photo-file-input']) el['photo-file-input'].addEventListener('change', function () {
      if (this.files && this.files.length) handlePhotoFile(this.files[0]);
      this.value = '';
    });
    if (el['photo-upload-consent']) el['photo-upload-consent'].addEventListener('change', updatePhotoControls);
    if (el['photo-camera-consent']) el['photo-camera-consent'].addEventListener('change', updatePhotoControls);
    if (el['photo-name']) el['photo-name'].addEventListener('input', updatePhotoControls);
    if (el['photo-identify-btn']) el['photo-identify-btn'].addEventListener('click', function () { runUploadAction('identify'); });
    if (el['photo-enroll-btn']) el['photo-enroll-btn'].addEventListener('click', function () { runUploadAction('enroll'); });
    for (var i = 0; i < el.modeTabs.length; i += 1) {
      el.modeTabs[i].addEventListener('click', function () { switchPhotoMode(this.getAttribute('data-photo-mode')); });
    }
    if (el['photo-camera-start']) el['photo-camera-start'].addEventListener('click', startCameraLiveness);
    if (el['photo-camera-retry']) el['photo-camera-retry'].addEventListener('click', startCameraLiveness);
    if (el['photo-camera-stop']) el['photo-camera-stop'].addEventListener('click', cancelCamera);
    if (el['photo-camera-identify']) el['photo-camera-identify'].addEventListener('click', function () { cameraCommit('identify'); });
    if (el['photo-camera-enroll']) el['photo-camera-enroll'].addEventListener('click', function () { cameraCommit('enroll'); });
    if (el['photo-threshold']) el['photo-threshold'].addEventListener('input', function () { applyThreshold(this.value, true); });
    if (el['photo-profiles-list']) el['photo-profiles-list'].addEventListener('click', function (event) {
      var button = event.target.closest ? event.target.closest('button[data-delete-profile]') : null;
      if (button) deleteProfile(button);
    });
    window.addEventListener('pagehide', function () {
      if (state.camera.running || state.camera.stream) stopCamera(false);
    });
  }

  function init(context) {
    ctx = context;
    cacheElements();
    bindEvents();
    state.initialized = true;
    updateEngineBadge();
    updatePhotoControls();
    setOnline(typeof ctx.getOnline === 'function' ? ctx.getOnline() : false);
  }

  window.FacePhotoApp = {
    init: init,
    setOnline: setOnline,
    onViewChange: onViewChange
  };
})();
