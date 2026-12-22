/* FaceID Access Lab · local dashboard controller (no external dependencies) */
(function () {
  'use strict';

  var VIEW_TITLES = {
    overview: '系统总览', photo: '真实照片识别', baseline: '1:N 人脸识别', 'scheme-a': '方案 A · 可撤销模板',
    'scheme-b': '方案 B · 声明式核验', 'scheme-c': '方案 C · 密态比对', combined: '组合方案 · A+B+C',
    evaluation: '综合评测', reports: '实验报告'
  };
  var VIEW_ORDER = ['overview', 'photo', 'baseline', 'scheme-a', 'scheme-b', 'scheme-c', 'combined', 'evaluation', 'reports'];
  var CONDITION_LABELS = { normal: '正常质量', low_quality: '低质量', intruder: '未注册冒名样本', gray_zone: '灰区样本', real_registered: '真实注册特征（模板回放）', cross_real: '其他真实身份（跨身份核验）' };
  var ROUTE_LABELS = {
    face: '刷脸 1:1 核验', card_or_manual: '刷卡 / 人工替代通道', manual_review: '灰区人工复核',
    face_denied: '刷脸拒绝', consent_required: '缺少单独同意', notice_required: '缺少告知确认',
    purpose_out_of_scope: '超出处理目的', alternative_denied: '替代凭证无效', unknown_identity: '未注册身份', identity_revoked: '身份已撤销 · 组合联动阻断'
  };
  var LIVE_CONTROL_IDS = [
    'baseline-user', 'baseline-sample', 'baseline-run', 'a-user', 'a-sample', 'a-revoke', 'a-reissue',
    'b-user', 'b-sample', 'b-consent', 'b-notice', 'b-valid', 'b-run', 'c-user', 'c-sample', 'c-run'
  ];

  var state = {
    mode: 'booting', overview: null, health: null, evaluation: null, evaluationSource: '',
    reports: null, reportActive: null, activeView: 'overview', faceMesh: null,
    baselineBusy: false,
    a: { status: null, busy: false, seq: 0 },
    b: { method: 'face', latest: null, events: [], busy: false, auditSummary: null },
    c: { result: null, busy: false },
    combo: { status: null, latest: null, busy: false }
  };
  var el = {};
  var confirmResolver = null;

  function cacheElements() {
    var nodes = document.querySelectorAll('[id]');
    for (var i = 0; i < nodes.length; i += 1) {
      var camel = nodes[i].id.replace(/-([a-z])/g, function (_, letter) { return letter.toUpperCase(); });
      el[camel] = nodes[i];
    }
  }

  function esc(value) {
    return String(value == null ? '' : value)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function icon(name) {
    return '<svg class="icon" aria-hidden="true"><use href="#i-' + name + '"></use></svg>';
  }

  function clamp(value, low, high) { return Math.max(low, Math.min(high, value)); }

  function formatScore(value) {
    return value === null || value === undefined || !Number.isFinite(Number(value)) ? '—' : Number(value).toFixed(4);
  }

  function formatThreshold(value) {
    return value === null || value === undefined || !Number.isFinite(Number(value)) ? '—' : Number(value).toFixed(2);
  }

  function formatMs(value) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    var number = Number(value);
    if (number < 0.01) return number.toFixed(4) + ' ms';
    if (number < 1) return number.toFixed(3) + ' ms';
    if (number < 100) return number.toFixed(2) + ' ms';
    return number.toFixed(1) + ' ms';
  }

  function formatBytes(value) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    var number = Number(value);
    if (number < 1024) return number.toFixed(0) + ' B';
    if (number < 1024 * 1024) return (number / 1024).toFixed(2) + ' KB';
    return (number / (1024 * 1024)).toFixed(2) + ' MB';
  }

  function formatPercent(value, digits) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    return (Number(value) * 100).toFixed(digits === undefined ? 1 : digits) + '%';
  }

  function formatByKind(value, format) {
    if (value === null || value === undefined || value === '') return '—';
    var number = Number(value);
    switch (format) {
      case 'percent': return formatPercent(value, 2);
      case 'decimal': return Number.isFinite(number) ? number.toFixed(4) : String(value);
      case 'integer': return Number.isFinite(number) ? String(Math.round(number)) : String(value);
      case 'bytes': return formatBytes(value);
      case 'ms': return formatMs(value);
      case 'sci': return Number.isFinite(number) ? number.toExponential(2) : String(value);
      case 'boolean': return value ? '通过' : '未通过';
      case 'version': return 'v' + value;
      case 'decision': return value === 'accept' ? '接受' : value === 'reject' ? '拒绝' : String(value);
      default: return String(value);
    }
  }

  function setServiceStatus(mode) {
    var dotClass = mode === 'online' ? 'is-online' : mode === 'offline' ? 'is-offline' : mode === 'error' ? 'is-error' : 'is-booting';
    var sidebarText = mode === 'online' ? '本地服务在线' : mode === 'offline' ? '离线快照预览' : mode === 'error' ? '本地服务异常' : '正在连接本地服务';
    var topText = mode === 'online' ? '在线' : mode === 'offline' ? '离线预览' : mode === 'error' ? '服务异常' : '连接中';
    [el.sidebarStatusDot, el.topbarStatusDot].forEach(function (dot) {
      if (!dot) return;
      dot.className = 'status-dot ' + dotClass;
    });
    if (el.sidebarStatusText) el.sidebarStatusText.textContent = sidebarText;
    if (el.topbarStatusText) el.topbarStatusText.textContent = topText;
    if (window.FacePhotoApp && typeof window.FacePhotoApp.setOnline === 'function') {
      window.FacePhotoApp.setOnline(mode === 'online');
    }
  }

  function toast(message, type) {
    var kind = type || 'info';
    var node = document.createElement('div');
    node.className = 'toast is-' + kind;
    var iconName = kind === 'success' ? 'check' : kind === 'error' ? 'alert' : 'info';
    node.innerHTML = icon(iconName) + '<span></span>';
    node.querySelector('span').textContent = String(message || '');
    el.toastRegion.appendChild(node);
    window.setTimeout(function () {
      node.classList.add('is-leaving');
      window.setTimeout(function () { if (node.parentNode) node.parentNode.removeChild(node); }, 230);
    }, kind === 'error' ? 6100 : 4300);
  }

  async function api(path, options) {
    var opts = Object.assign({ method: 'GET', headers: { Accept: 'application/json' }, cache: 'no-store' }, options || {});
    if (opts.body !== undefined && typeof opts.body !== 'string') {
      opts.headers = Object.assign({}, opts.headers, { 'Content-Type': 'application/json' });
      opts.body = JSON.stringify(opts.body);
    }
    var response;
    try { response = await fetch(path, opts); }
    catch (networkError) {
      var offlineError = new Error('无法连接本地服务，请确认启动窗口仍在运行。');
      offlineError.network = true;
      throw offlineError;
    }
    var payload;
    try { payload = await response.json(); }
    catch (parseError) { throw new Error('本地服务返回了无法识别的响应。'); }
    if (!response.ok || (payload && payload.ok === false)) {
      var requestError = new Error((payload && payload.error) || ('请求失败（HTTP ' + response.status + '）'));
      requestError.status = response.status;
      throw requestError;
    }
    return payload;
  }

  function handleApiError(error) {
    var message = error && error.message ? error.message : '请求失败，请稍后重试。';
    toast(message, 'error');
    if (error && error.network) {
      state.mode = 'offline';
      setServiceStatus('offline');
      setOfflineControls(true);
      renderRuntime();
    }
  }

  function setBusy(button, busy) {
    if (!button) return;
    button.classList.toggle('is-busy', Boolean(busy));
    button.disabled = Boolean(busy) || state.mode !== 'online';
  }

  function setOfflineControls(offline) {
    LIVE_CONTROL_IDS.forEach(function (id) { if (el[id]) el[id].disabled = offline; });
    var methodButtons = document.querySelectorAll('.method-tab');
    for (var i = 0; i < methodButtons.length; i += 1) methodButtons[i].disabled = offline;
    if (offline) {
      if (el.aRevoke) el.aRevoke.disabled = true;
      if (el.aReissue) el.aReissue.disabled = true;
      ['comboRun', 'comboRevoke', 'comboReissue', 'comboCard', 'comboManual'].forEach(function (key) { if (el[key]) el[key].disabled = true; });
      if (el.reportDownload) el.reportDownload.disabled = true;
    }
    ['comboUser', 'comboSample', 'comboConsent', 'comboNotice'].forEach(function (key) { if (el[key]) el[key].disabled = offline; });
  }

  function showLoadingSelects() {
    ['baselineUser', 'aUser', 'bUser', 'cUser', 'comboUser'].forEach(function (key) {
      var select = el[key];
      if (!select) return;
      select.innerHTML = '<option value="">正在读取演示数据…</option>';
      select.disabled = true;
    });
    ['baselineSample', 'aSample', 'bSample', 'cSample', 'comboSample'].forEach(function (key) {
      var select = el[key];
      if (!select) return;
      select.innerHTML = '<option value="">请先选择身份</option>';
      select.disabled = true;
    });
  }

  /* ---------------------------------------------------------------- navigation */
  function openSidebar() {
    if (!el.sidebar) return;
    el.sidebar.classList.add('is-open');
    el.navBackdrop.classList.add('is-open');
    el.navToggle.setAttribute('aria-expanded', 'true');
    document.body.classList.add('nav-open');
  }

  function closeSidebar() {
    if (!el.sidebar) return;
    el.sidebar.classList.remove('is-open');
    el.navBackdrop.classList.remove('is-open');
    el.navToggle.setAttribute('aria-expanded', 'false');
    document.body.classList.remove('nav-open');
  }

  function goTo(view, updateUrl) {
    if (!VIEW_TITLES[view]) return;
    state.activeView = view;
    var links = document.querySelectorAll('.nav-link[data-view]');
    for (var i = 0; i < links.length; i += 1) {
      var active = links[i].getAttribute('data-view') === view;
      links[i].classList.toggle('is-active', active);
      if (active) links[i].setAttribute('aria-current', 'page'); else links[i].removeAttribute('aria-current');
    }
    VIEW_ORDER.forEach(function (name) {
      var section = el['view' + name.split('-').map(function (part) { return part.charAt(0).toUpperCase() + part.slice(1); }).join('')];
      if (!section) section = document.getElementById('view-' + name);
      if (!section) return;
      var active = name === view;
      section.hidden = !active;
      section.classList.toggle('is-active', active);
    });
    el.pageCrumb.textContent = VIEW_TITLES[view];
    document.title = VIEW_TITLES[view] + ' · FaceID 校园人脸识别门禁';
    closeSidebar();
    if (state.faceMesh) state.faceMesh.setActive(view === 'overview');
    if (window.FacePhotoApp && typeof window.FacePhotoApp.onViewChange === 'function') {
      window.FacePhotoApp.onViewChange(view);
    }
    if (updateUrl && window.location.hash !== '#' + view) history.pushState(null, '', '#' + view);
    window.scrollTo({ top: 0, behavior: 'auto' });
  }

  /* -------------------------------------------------------------------- dialog */
  function askConfirm(options) {
    return new Promise(function (resolve) {
      confirmResolver = resolve;
      el.confirmTitle.textContent = options.title || '确认操作';
      el.confirmMessage.textContent = options.message || '';
      el.confirmOk.textContent = options.confirmLabel || '确认';
      el.confirmOk.className = 'btn ' + (options.danger === false ? 'btn-primary' : 'btn-danger');
      if (el.confirmDialog.open) el.confirmDialog.close();
      el.confirmDialog.showModal();
    });
  }

  function settleConfirm(answer) {
    if (el.confirmDialog && el.confirmDialog.open) el.confirmDialog.close();
    if (!confirmResolver) return;
    var resolver = confirmResolver;
    confirmResolver = null;
    resolver(Boolean(answer));
  }

  /* ---------------------------------------------------------------- connection */
  async function connectLive(manual) {
    if (state.mode === 'online' && !manual) return true;
    if (!manual) setServiceStatus('booting');
    if (el.btnRefreshHealth) el.btnRefreshHealth.classList.add('is-busy');
    try {
      var pair = await Promise.all([api('/api/health'), api('/api/overview')]);
      state.health = pair[0];
      state.overview = pair[1];
      if (state.overview.evaluation) {
        state.evaluation = state.overview.evaluation;
        state.evaluationSource = 'api-snapshot';
      }
      state.mode = 'online';
      setServiceStatus('online');
      setOfflineControls(false);
      populateAllControls();
      renderOverview();
      renderEvaluation();
      if (state.reports && state.reports.available) {
        renderReportTabs();
        if (el.reportDownload) el.reportDownload.disabled = false;
      }
      var jobs = [];
      if (!state.evaluation) jobs.push(loadEvaluation());
      else renderEvaluation();
      jobs.push(loadReports(), loadAStatus(), loadBStatus(), loadCombinedStatus());
      await Promise.allSettled(jobs);
      if (manual) toast(state.overview ? '本地服务已连接，状态已刷新。' : '状态已刷新。', 'success');
      return true;
    } catch (error) {
      state.mode = 'offline';
      setServiceStatus('offline');
      setOfflineControls(true);
      if (!state.evaluation && window.FACEID_SNAPSHOT) {
        state.evaluation = window.FACEID_SNAPSHOT;
        state.evaluationSource = 'offline-snapshot';
      }
      if (!state.overview) buildOfflineOverview();
      renderOverview();
      renderEvaluation();
      renderReportsOffline();
      renderRuntime();
      if (manual) toast(error.message || '仍无法连接本地服务。', 'error');
      else toast('未检测到本地服务，当前以离线快照模式展示已有评测。', 'info');
      return false;
    } finally {
      if (el.btnRefreshHealth) el.btnRefreshHealth.classList.remove('is-busy');
    }
  }

  function buildOfflineOverview() {
    var snapshot = window.FACEID_SNAPSHOT || {};
    var meta = snapshot.metadata || {};
    var isSynthetic = Boolean(meta.is_synthetic);
    var thresholdValue = meta.threshold;
    if ((thresholdValue === null || thresholdValue === undefined) && meta.thresholds) {
      thresholdValue = meta.thresholds.scheme_b || meta.thresholds.baseline || 0;
    }
    state.overview = {
      synthetic: isSynthetic,
      warning: meta.warning || (isSynthetic ? '合成演示数据仅用于验证框架与指标口径。' : 'LFW 公开照片真实测量离线快照。'),
      identities: [], intruder_identities: [], samples: [],
      counts: {
        identities: meta.n_identities || 0, genuine_probes: meta.n_genuine_probes || 0,
        intruder_probes: meta.n_intruder_probes || 0, gray_probes: 0,
        by_condition: null
      },
      config: { threshold: thresholdValue || 0, embedding_dim: 512, template_dim: 256, seed: meta.seed || '—' },
      capabilities: {},
      dataset_label: isSynthetic ? '合成演示 Embedding（离线快照）' : 'LFW-deepfunneled 真实测量（离线快照）',
      source: {
        evaluation: isSynthetic ? 'results/evaluation.json' : 'results/lfw_evaluation.json',
        samples: '离线静态快照'
      }
    };
  }

  function applyOfflinePreview() {
    state.mode = 'offline';
    state.evaluation = window.FACEID_SNAPSHOT || null;
    state.evaluationSource = 'file-snapshot';
    setServiceStatus('offline');
    buildOfflineOverview();
    renderOverview();
    renderEvaluation();
    renderReportsOffline();
    renderRuntime();
    setOfflineControls(true);
    ['baselineUser', 'aUser', 'bUser', 'cUser', 'comboUser'].forEach(function (key) {
      if (!el[key]) return;
      el[key].innerHTML = '<option value="">启动本地服务后可用</option>';
      el[key].disabled = true;
    });
    ['baselineSample', 'aSample', 'bSample', 'cSample', 'comboSample'].forEach(function (key) {
      if (!el[key]) return;
      el[key].innerHTML = '<option value="">离线快照不含实时样本</option>';
      el[key].disabled = true;
    });
    if (el.aStatusBadge) el.aStatusBadge.textContent = '需要本地服务';
    if (el.cBackendBadge) el.cBackendBadge.textContent = '离线预览 · 后端未知';
    if (el.overviewCState) el.overviewCState.textContent = '离线预览';
  }

  /* ----------------------------------------------------------------- overview */
  function renderOverview() {
    if (!state.overview) return;
    var info = state.overview;
    var counts = info.counts || {};
    var config = info.config || {};
    if (el.heroTagIdentities) el.heroTagIdentities.textContent = (counts.identities || 0) + ' 个注册身份';
    if (el.heroTagThreshold) el.heroTagThreshold.textContent = formatThreshold(config.threshold);
    if (el.statIdentities) el.statIdentities.textContent = String(counts.identities == null ? '—' : counts.identities);
    if (el.statProbes) el.statProbes.textContent = String(counts.genuine_probes == null ? '—' : counts.genuine_probes);
    if (el.statIntruders) el.statIntruders.textContent = String(counts.intruder_probes == null ? '—' : counts.intruder_probes);
    if (el.statThreshold) el.statThreshold.textContent = formatThreshold(config.threshold);
    if (el.overviewWarningText) el.overviewWarningText.textContent = info.warning || '合成演示数据仅用于验证项目流程。';
    if (el.overviewDatasetTag) el.overviewDatasetTag.textContent = info.dataset_label || '合成 Embedding';
    renderDistribution(info);
    renderRuntime();
    renderCBackendBadge();
    renderOverviewCState();
  }

  function renderDistribution(info) {
    if (!el.sampleDistribution) return;
    var counts = info.counts || {};
    var by = counts.by_condition || null;
    var rows = [];
    if (by) {
      rows = [
        { label: '正常质量', note: '正常探测样本', count: by.normal || 0, cls: 'normal' },
        { label: '低质量', note: '低质量探测样本', count: by.low_quality || 0, cls: 'low' },
        { label: '冒名探测', note: '来自未注册身份', count: by.intruder || 0, cls: 'intruder' },
        { label: '灰区复核', note: '方案 B 临界样本', count: by.gray_zone || 0, cls: 'gray' }
      ];
      if (by.real_registered) rows.push({ label: '真实注册特征', note: '照片库已注册特征（模板回放）', count: by.real_registered, cls: 'normal' });
      if (by.cross_real) rows.push({ label: '其他真实身份', note: '真实照片库跨身份核验', count: by.cross_real, cls: 'intruder' });
    } else {
      rows = [
        { label: '真实探测样本', note: '离线快照仅含汇总数', count: counts.genuine_probes || 0, cls: 'normal' },
        { label: '冒名探测样本', note: '来自未注册身份', count: counts.intruder_probes || 0, cls: 'intruder' }
      ];
    }
    var max = 1;
    rows.forEach(function (row) { if (row.count > max) max = row.count; });
    el.sampleDistribution.innerHTML = rows.map(function (row) {
      var width = clamp((row.count / max) * 100, row.count ? 3 : 0, 100);
      return '<div class="dist-row">' +
        '<div class="dist-label"><span class="dist-dot ' + row.cls + '"></span><div><strong>' + esc(row.label) + '</strong><small>' + esc(row.note) + '</small></div></div>' +
        '<div class="dist-track"><div class="dist-fill ' + row.cls + '" style="width:' + width.toFixed(1) + '%"></div></div>' +
        '<span class="dist-value">' + esc(row.count) + '</span></div>';
    }).join('');
  }

  function runtimeRow(iconName, title, detail, stateText, stateClass) {
    return '<div class="runtime-row"><span class="runtime-icon">' + icon(iconName) + '</span>' +
      '<div class="runtime-copy"><strong>' + esc(title) + '</strong><small>' + esc(detail) + '</small></div>' +
      '<span class="mini-state ' + stateClass + '">' + esc(stateText) + '</span></div>';
  }

  function renderRuntime() {
    if (!el.backendStatusList) return;
    var health = state.health;
    if (state.mode !== 'online' || !health) {
      el.backendStatusList.innerHTML =
        runtimeRow('server', '本地 Python 服务', '通过 HTML/server.py 启动后可进行实时操作', '未连接', 'is-neutral') +
        runtimeRow('lock', '方案 C 密态后端', '离线快照无法判断当前 TenSEAL 环境', '待检查', 'is-neutral') +
        runtimeRow('search', 'ArcFace 权重', '离线静态查看不加载模型', '未检查', 'is-neutral') +
        runtimeRow('file', '评测快照', state.evaluation ? '已载入打包时 results/evaluation.json' : '尚无评测快照', state.evaluation ? '可查看' : '缺失', state.evaluation ? 'is-ok' : 'is-warn');
      if (el.overviewRuntimeTag) el.overviewRuntimeTag.textContent = '离线快照';
      return;
    }
    var onnx = Boolean(health.onnxruntime_installed);
    var weights = Boolean(health.arcface_weights_present);
    el.backendStatusList.innerHTML =
      runtimeRow('cpu', 'Python 运行时', 'Python ' + health.python_version + ' · 本地标准库 HTTP 服务', '就绪', 'is-ok') +
      runtimeRow('lock', '方案 C 密态后端', health.tenseal_installed ? '已检测到 TenSEAL，首次比对时初始化' : '未检测到 TenSEAL，本次将使用明文模拟器', health.tenseal_installed ? '可用' : '降级模拟', health.tenseal_installed ? 'is-ok' : 'is-warn') +
      runtimeRow('search', 'ArcFace 权重', 'onnxruntime ' + (onnx ? '已安装' : '未安装') + ' · 权重文件' + (weights ? '存在' : '缺失（实时仍用合成数据）'), weights && onnx ? '完整' : '不影响演示', weights && onnx ? 'is-ok' : 'is-neutral') +
      runtimeRow('database', '实时交互身份', '合成演示 ' + ((state.overview.counts && state.overview.counts.synthetic_identities) || 6) + ' 个 + 真实照片库 ' + ((state.overview.counts && state.overview.counts.real_profiles) || 0) + ' 个 · 原始向量不暴露', '已载入', 'is-ok');
    if (el.overviewRuntimeTag) el.overviewRuntimeTag.textContent = '本地运行中';
  }

  function renderOverviewCState() {
    if (!el.overviewCState) return;
    if (state.mode !== 'online') { el.overviewCState.textContent = '离线预览 · 需本地服务'; return; }
    if (state.c.result) {
      el.overviewCState.textContent = state.c.result.is_secure ? '真实 CKKS 已运行' : '明文模拟 · 未加密';
    } else {
      el.overviewCState.textContent = state.health && state.health.tenseal_installed ? 'TenSEAL 已检测 · 可运行真实 CKKS' : '未检测到 TenSEAL · 可降级模拟';
    }
  }

  function renderCBackendBadge() {
    if (!el.cBackendBadge) return;
    var badge = el.cBackendBadge;
    if (state.c.result) {
      if (state.c.result.is_secure) {
        badge.textContent = '真实 CKKS · ' + state.c.result.backend;
        badge.className = 'tag tag-success';
      } else {
        badge.textContent = '本次为明文模拟 · 未加密';
        badge.className = 'tag tag-amber';
      }
    } else if (state.mode === 'online' && state.health) {
      if (state.health.tenseal_installed) {
        badge.textContent = 'TenSEAL 已检测 · 首次比对初始化';
        badge.className = 'tag tag-teal';
      } else {
        badge.textContent = '未检测到 TenSEAL · 将降级模拟';
        badge.className = 'tag tag-amber';
      }
    } else {
      badge.textContent = '离线预览 · 后端未知';
      badge.className = 'tag tag-neutral';
    }
  }

  /* ------------------------------------------------------------ shared selectors */
  function optionForSample(sample) {
    var condition = sample.condition === 'normal' ? '正常质量样本' :
      sample.condition === 'low_quality' ? '低质量样本' :
      sample.condition === 'intruder' ? '冒名样本' :
      sample.condition === 'real_registered' ? '真实注册特征（模板回放）' :
      sample.condition === 'cross_real' ? '其他真实身份（跨身份核验）' : '灰区复核样本';
    return { value: sample.id, label: condition + ' · ' + sample.id };
  }

  function setSelectOptions(select, groups) {
    if (!select) return;
    var previous = select.value;
    var populated = groups.filter(function (group) { return group.items.length > 0; });
    select.innerHTML = '';
    if (!populated.length) {
      var empty = document.createElement('option');
      empty.value = '';
      empty.textContent = '暂无可选样本';
      select.appendChild(empty);
      return;
    }
    populated.forEach(function (group) {
      var parent = select;
      if (populated.length > 1) {
        parent = document.createElement('optgroup');
        parent.label = group.label;
        select.appendChild(parent);
      }
      group.items.forEach(function (item) {
        var option = document.createElement('option');
        option.value = item.value;
        option.textContent = item.label;
        parent.appendChild(option);
      });
    });
    var found = false;
    for (var i = 0; i < select.options.length; i += 1) {
      if (select.options[i].value === previous) { found = true; break; }
    }
    if (found) select.value = previous;
    else if (select.options.length) select.selectedIndex = 0;
  }

  function crossSampleGroups(uid, includeGray) {
    var samples = (state.overview && state.overview.samples) || [];
    var genuine = samples.filter(function (s) { return !s.is_intruder && s.user === uid && s.condition !== 'gray_zone' && (!s.for_user || s.for_user === uid); });
    var gray = includeGray ? samples.filter(function (s) { return s.user === uid && s.condition === 'gray_zone' && (!s.for_user || s.for_user === uid); }) : [];
    var intruders = samples.filter(function (s) { return s.is_intruder && (!s.for_user || s.for_user === uid); });
    return [
      { label: '本人样本', items: genuine.map(optionForSample) },
      { label: '灰区复核样本', items: gray.map(optionForSample) },
      { label: '冒名样本', items: intruders.map(optionForSample) }
    ];
  }

  function findSample(uid, sid) {
    var samples = (state.overview && state.overview.samples) || [];
    for (var i = 0; i < samples.length; i += 1) {
      var sample = samples[i];
      if (sample.id !== sid) continue;
      if (sample.for_user && sample.for_user !== uid) continue;
      if (sample.user === uid || (sample.is_intruder && !sample.is_gray)) return sample;
    }
    return null;
  }

  function populateAllControls() {
    if (!state.overview) return;
    var info = state.overview;
    var identities = (info.identities || []).map(function (uid) { return { value: uid, label: uid + ' · 合成注册身份' }; });
    var intruders = (info.intruder_identities || []).map(function (uid) { return { value: uid, label: uid + ' · 未注册冒名者' }; });
    var realIdentities = (info.real_profiles || []).map(function (item) {
      var countLabel = item.samples > 1 ? '（' + item.samples + ' 张样本）' : '';
      return { value: item.uid, label: item.label + countLabel };
    });
    var identityGroups = [{ label: '合成演示身份', items: identities }];
    if (realIdentities.length) identityGroups.unshift({ label: '真实照片识别库（已注册 ArcFace 特征）', items: realIdentities });
    setSelectOptions(el.baselineUser, [{ label: '已注册身份', items: identities }, { label: '未注册冒名者', items: intruders }]);
    setSelectOptions(el.aUser, identityGroups);
    setSelectOptions(el.bUser, identityGroups);
    setSelectOptions(el.cUser, identityGroups);
    setSelectOptions(el.comboUser, identityGroups);
    populateBaselineSamples();
    populateASamples(true);
    populateBSamples();
    populateCSamples();
    populateComboSamples();
  }

  /* ----------------------------------------------------------------- baseline */
  function baselineEmptyHtml() {
    return '<div class="empty-state"><div class="empty-visual">' + icon('scan') + '</div>' +
      '<h3>等待一次识别请求</h3><p>在左侧选择观察对象与探测样本，点击“执行 1:N 识别”。结果会展示 Top-1 身份、阈值判定与全库候选排名。</p></div>';
  }

  function resetBaselineResult() {
    if (!el.baselineResult) return;
    el.baselineResult.classList.remove('is-deny');
    el.baselineResult.innerHTML = baselineEmptyHtml();
  }

  function updateBaselineSampleInfo() {
    if (!el.baselineSampleInfo) return;
    var uid = el.baselineUser ? el.baselineUser.value : '';
    var sid = el.baselineSample ? el.baselineSample.value : '';
    var sample = findSample(uid, sid);
    if (!sample) {
      el.baselineSampleInfo.innerHTML = '<span class="sample-pulse"></span><span>选择样本后，这里会显示它的采集条件。</span>';
      return;
    }
    var label = CONDITION_LABELS[sample.condition] || sample.condition;
    el.baselineSampleInfo.innerHTML = '<span class="sample-pulse"></span><span><strong>' + esc(label) + '</strong> · ' + esc(sample.description) + '</span>';
  }

  function populateBaselineSamples() {
    if (!el.baselineUser) return;
    var uid = el.baselineUser.value;
    var samples = ((state.overview && state.overview.samples) || []).filter(function (sample) {
      return sample.user === uid && sample.condition !== 'gray_zone';
    });
    setSelectOptions(el.baselineSample, [{ label: '探测样本', items: samples.map(optionForSample) }]);
    updateBaselineSampleInfo();
  }

  async function runBaseline() {
    if (state.mode !== 'online' || state.baselineBusy) return;
    var uid = el.baselineUser.value;
    var sid = el.baselineSample.value;
    if (!uid || !sid) { toast('请先选择观察对象和探测样本。', 'error'); return; }
    state.baselineBusy = true;
    setBusy(el.baselineRun, true);
    if (el.baselineUser) el.baselineUser.disabled = true;
    if (el.baselineSample) el.baselineSample.disabled = true;
    try {
      var result = await api('/api/baseline/identify', { method: 'POST', body: { user_id: uid, sample_id: sid } });
      renderBaselineResult(result);
    } catch (error) {
      handleApiError(error);
    } finally {
      state.baselineBusy = false;
      if (state.mode === 'online') {
        if (el.baselineUser) el.baselineUser.disabled = false;
        if (el.baselineSample) el.baselineSample.disabled = false;
      }
      setBusy(el.baselineRun, false);
    }
  }

  function renderBaselineResult(result) {
    if (!el.baselineResult) return;
    var score = Number(result.top_score);
    var threshold = Number(result.threshold);
    var accepted = Boolean(result.accepted);
    var scorePct = clamp(((score + 1) / 2) * 100, 0, 100);
    var thresholdPct = clamp(((threshold + 1) / 2) * 100, 0, 100);
    var diff = score - threshold;
    var rankRows = (result.ranking || []).map(function (item, index) {
      var value = Number(item[1]);
      var width = clamp(Math.max(0, value) * 100, 1.5, 100);
      return '<div class="ranking-row ' + (index === 0 ? 'is-top' : '') + '">' +
        '<span class="rank-index">' + String(index + 1).padStart(2, '0') + '</span>' +
        '<span class="rank-name">' + esc(item[0]) + '</span>' +
        '<div class="rank-track"><div class="rank-fill" style="width:' + width.toFixed(2) + '%"></div><span class="rank-threshold-mark" style="left:' + clamp(threshold * 100, 0, 100).toFixed(2) + '%"></span></div>' +
        '<span class="rank-score">' + formatScore(value) + '</span></div>';
    }).join('');
    var note;
    if (result.is_intruder) {
      note = accepted ? '异常：未注册冒名样本被误放行。' : '未注册冒名样本被拒绝。Top-1 候选只是“最接近的已注册模板”，不代表真实身份。';
    } else if (accepted) {
      note = '现场特征与 Top-1 模板的相似度达到阈值 ' + formatThreshold(threshold) + '，原方案会执行开门。';
    } else {
      note = '现场特征未达到阈值 ' + formatThreshold(threshold) + '，原方案不会开门。';
    }
    var observedLabel = result.is_intruder ? '未注册冒名者' : '已注册身份';
    var summaryClass = accepted ? 'is-accept' : 'is-deny';
    el.baselineResult.classList.toggle('is-deny', !accepted);
    el.baselineResult.innerHTML =
      '<div class="result-head"><div><p class="eyebrow">TOP-1 MATCH</p>' +
        '<div class="identity-line"><strong class="identity-code">' + esc(result.predicted_user_id) + '</strong>' +
        '<span class="decision-badge ' + summaryClass + '">' + (accepted ? '达到阈值 · 放行' : '低于阈值 · 拒绝') + '</span></div></div>' +
        '<div class="result-observation"><span>观察对象</span><strong>' + esc(result.user_id) + '</strong><small>' + esc(observedLabel) + ' · ' + esc(result.condition_label || CONDITION_LABELS[result.sample_condition] || '') + '</small></div></div>' +
      '<div class="score-block"><div class="score-top"><span>Top-1 余弦相似度</span><strong>' + formatScore(score) + '</strong></div>' +
        '<div class="score-track"><div class="score-fill" style="--score:' + scorePct.toFixed(2) + '%"></div>' +
        '<div class="score-threshold" style="--threshold:' + thresholdPct.toFixed(2) + '%"><span>阈值 ' + formatThreshold(threshold) + '</span></div></div>' +
        '<div class="score-scale"><span>-1.0</span><span>0.0</span><span>+1.0</span></div></div>' +
      '<div class="summary-cells">' +
        '<div class="summary-cell"><span>与阈值之差</span><strong>' + (diff >= 0 ? '+' : '') + diff.toFixed(4) + '</strong><small>Top-1 − 阈值</small></div>' +
        '<div class="summary-cell"><span>全库比较次数</span><strong>' + esc(result.comparisons) + ' 次</strong><small>每个模板逐一比较</small></div>' +
        '<div class="summary-cell"><span>模板保护状态</span><strong>明文</strong><small>中央模板库可直接比对</small></div></div>' +
      '<div class="subsection-title"><h4>候选身份排名</h4><span>1:N 全库比较 · 竖线为阈值 ' + formatThreshold(threshold) + '</span></div>' +
      '<div class="ranking-list">' + rankRows + '</div>' +
      '<div class="notice notice-blue result-note">' + icon('info') + '<p><strong>如何解读</strong>' + esc(note) + '</p></div>';
  }

  /* ----------------------------------------------------------------- scheme A */
  function populateASamples(skipLoad) {
    if (!el.aUser || !el.aSample) return;
    var uid = el.aUser.value;
    setSelectOptions(el.aSample, crossSampleGroups(uid, false));
    if (!skipLoad && state.mode === 'online') loadAStatus();
  }

  function renderAEmpty(message) {
    if (el.aStatusBadge) { el.aStatusBadge.textContent = '需要本地服务'; el.aStatusBadge.className = 'tag tag-neutral'; }
    if (el.aTemplateState) el.aTemplateState.textContent = '—';
    if (el.aKeyVersion) el.aKeyVersion.textContent = '—';
    if (el.aArchived) el.aArchived.textContent = '—';
    if (el.aAccepted) el.aAccepted.textContent = '—';
    if (el.aScoreLabel) el.aScoreLabel.textContent = '相似度 —';
    if (el.aRevoke) el.aRevoke.disabled = true;
    if (el.aReissue) el.aReissue.disabled = true;
    if (el.aExplanation) el.aExplanation.innerHTML = icon('info') + '<span>' + esc(message || '加载模板状态后可用。') + '</span>';
    if (el.aHistory) el.aHistory.innerHTML = '<div class="table-empty">尚未读取到签发记录。</div>';
  }

  async function loadAStatus() {
    if (state.mode !== 'online' || !el.aUser || !el.aSample) return;
    var uid = el.aUser.value;
    var sid = el.aSample.value;
    if (!uid || !sid) return;
    var seq = state.a.seq + 1;
    state.a.seq = seq;
    try {
      var data = await api('/api/scheme-a/status?user_id=' + encodeURIComponent(uid) + '&sample_id=' + encodeURIComponent(sid));
      if (seq !== state.a.seq) return;
      state.a.status = data;
      renderA(data);
    } catch (error) {
      if (seq !== state.a.seq) return;
      handleApiError(error);
    }
  }

  function setMetricClass(node, className) {
    if (!node) return;
    node.classList.remove('is-ok', 'is-bad', 'is-warn', 'is-active', 'is-revoked', 'is-denied', 'is-blocked');
    if (className) node.classList.add(className);
  }

  function renderA(data) {
    if (!data) return;
    var active = Boolean(data.active);
    var accepted = Boolean(data.accepted);
    var score = data.score === null || data.score === undefined ? null : Number(data.score);
    if (el.aStatusBadge) {
      el.aStatusBadge.textContent = active ? '模板活动' : (data.archived ? '密钥已销毁' : '尚未签发');
      el.aStatusBadge.className = 'tag ' + (active ? 'tag-success' : data.archived ? 'tag-amber' : 'tag-neutral');
    }
    if (el.aTemplateState) {
      el.aTemplateState.textContent = active ? '活动' : '已撤销';
      setMetricClass(el.aTemplateState, active ? 'is-ok' : 'is-bad');
    }
    if (el.aKeyVersion) {
      el.aKeyVersion.textContent = active && data.version !== null ? 'v' + data.version : '已销毁';
      setMetricClass(el.aKeyVersion, active ? 'is-ok' : 'is-bad');
    }
    if (el.aArchived) {
      el.aArchived.textContent = data.archived + ' 份';
      setMetricClass(el.aArchived, data.archived ? 'is-warn' : null);
    }
    if (el.aAccepted) {
      el.aAccepted.textContent = accepted ? '核验通过' : '核验拒绝';
      setMetricClass(el.aAccepted, accepted ? 'is-ok' : 'is-bad');
    }
    if (el.aScoreLabel) el.aScoreLabel.textContent = score === null ? '未得到相似度分数' : '相似度 ' + formatScore(score);
    if (el.aScopeNote) el.aScopeNote.textContent = data.scope_note || '';

    setMetricClass(el.aNodeKey, active ? 'is-active' : 'is-revoked');
    setMetricClass(el.aNodeTemplate, active ? 'is-active' : 'is-revoked');
    setMetricClass(el.aNodeResult, accepted ? 'is-active' : 'is-denied');
    if (el.aNodeKeyMeta) el.aNodeKeyMeta.textContent = active ? '密钥 v' + data.version + ' · 可用' : '密钥已销毁 · 不可重建';
    if (el.aNodeTemplateMeta) el.aNodeTemplateMeta.textContent = active ? '活动 · ' + formatBytes(data.template_bytes) : '归档 ' + data.archived + ' 份 · 不可用';
    if (el.aNodeResult) {
      var strong = el.aNodeResult.querySelector('strong');
      if (strong) strong.textContent = accepted ? '核验通过' : '核验拒绝';
    }
    if (el.aNodeResultMeta) el.aNodeResultMeta.textContent = score === null ? '无有效分数' : '相似度 ' + formatScore(score);

    var explanation = '';
    var explanationClass = 'inline-message';
    if (!active) {
      explanation = '密钥已销毁：归档中仍有 ' + data.archived + ' 份旧模板向量，但系统无法重建同一投影，当前核验无法产生分数。可点击“重新签发新模板”生成新密钥版本。';
      explanationClass += ' is-warn';
    } else if (accepted) {
      explanation = '密钥 v' + data.version + ' 有效，活动模板可完成核验，当前样本相似度 ' + formatScore(score) + ' 达到阈值 ' + formatThreshold(data.threshold) + '。';
      explanationClass += ' is-ok';
    } else {
      explanation = '密钥 v' + data.version + ' 有效，但当前查询样本' + (data.is_intruder ? '来自未注册冒名者' : '未达到阈值') + '，核验拒绝（分数 ' + formatScore(score) + '）。';
    }
    if (el.aExplanation) el.aExplanation.innerHTML = icon(active && accepted ? 'check' : !active ? 'alert' : 'info') + '<span>' + esc(explanation) + '</span>';
    if (el.aExplanation) el.aExplanation.className = explanationClass;

    var history = data.history || [];
    var items = history.map(function (entry) {
      return '<div class="timeline-item"><span class="timeline-dot"></span><div class="timeline-body"><strong>v' + esc(entry.version) + ' · ' + esc(entry.event) + '</strong><small>' + esc(data.user_id) + ' 的独立密钥与模板投影</small><span>' + esc(formatAuditTime(entry.created_at)) + '</span></div></div>';
    }).join('');
    if (!active && data.archived) {
      items += '<div class="timeline-item is-revoked"><span class="timeline-dot"></span><div class="timeline-body"><strong>密钥已销毁 · 模板归档</strong><small>旧模板保留 ' + esc(data.archived) + ' 份向量，但不可再比对</small><span>当前状态</span></div></div>';
    }
    if (el.aHistory) el.aHistory.innerHTML = items || '<div class="table-empty">暂无签发记录。</div>';

    if (el.aRevoke) el.aRevoke.disabled = state.mode !== 'online' || !active || state.a.busy;
    if (el.aReissue) el.aReissue.disabled = state.mode !== 'online' || active || !data.archived || state.a.busy;
  }

  async function handleRevoke() {
    if (state.mode !== 'online' || state.a.busy || !state.a.status || !state.a.status.active) return;
    var uid = state.a.status.user_id;
    var confirmed = await askConfirm({
      title: '撤销 ' + uid + ' 的模板并销毁密钥？',
      message: '这会移除当前进程中的活动模板与密钥版本。旧模板会保留在归档中，但失去比对能力；重启本地服务后可重置演示状态。',
      confirmLabel: '确认撤销密钥'
    });
    if (!confirmed) return;
    state.a.busy = true;
    setBusy(el.aRevoke, true);
    if (el.aReissue) el.aReissue.disabled = true;
    if (el.aUser) el.aUser.disabled = true;
    if (el.aSample) el.aSample.disabled = true;
    try {
      var sid = el.aSample.value;
      var result = await api('/api/scheme-a/revoke', { method: 'POST', body: { user_id: uid, sample_id: sid } });
      state.a.status = result;
      renderA(result);
      toast('已撤销 ' + uid + '：密钥已销毁，旧模板归档但不可比对。', 'success');
    } catch (error) {
      handleApiError(error);
    } finally {
      state.a.busy = false;
      if (state.mode === 'online') {
        if (el.aUser) el.aUser.disabled = false;
        if (el.aSample) el.aSample.disabled = false;
      }
      setBusy(el.aRevoke, false);
      if (state.a.status) renderA(state.a.status); else renderAEmpty();
    }
  }

  async function handleReissue() {
    if (state.mode !== 'online' || state.a.busy || !state.a.status || state.a.status.active) return;
    var uid = state.a.status.user_id;
    state.a.busy = true;
    setBusy(el.aReissue, true);
    if (el.aRevoke) el.aRevoke.disabled = true;
    if (el.aUser) el.aUser.disabled = true;
    if (el.aSample) el.aSample.disabled = true;
    try {
      var sid = el.aSample.value;
      var result = await api('/api/scheme-a/reissue', { method: 'POST', body: { user_id: uid, sample_id: sid } });
      state.a.status = result;
      renderA(result);
      toast('已为 ' + uid + ' 签发密钥 v' + result.version + ' 与新模板。', 'success');
    } catch (error) {
      handleApiError(error);
    } finally {
      state.a.busy = false;
      if (state.mode === 'online') {
        if (el.aUser) el.aUser.disabled = false;
        if (el.aSample) el.aSample.disabled = false;
      }
      setBusy(el.aReissue, false);
      if (state.a.status) renderA(state.a.status); else renderAEmpty();
    }
  }

  /* ----------------------------------------------------------------- scheme B */
  function populateBSamples() {
    if (!el.bUser || !el.bSample) return;
    var uid = el.bUser.value;
    setSelectOptions(el.bSample, crossSampleGroups(uid, true));
  }

  function setBFormDisabled(disabled) {
    [el.bUser, el.bSample, el.bConsent, el.bNotice, el.bValid].forEach(function (node) { if (node) node.disabled = disabled; });
    var buttons = document.querySelectorAll('.method-tab');
    for (var i = 0; i < buttons.length; i += 1) buttons[i].disabled = disabled;
  }

  function bEmptyHtml(method) {
    if (method === 'card') {
      return '<div class="empty-state"><div class="empty-visual teal">' + icon('card') + '</div><h3>使用校园卡 / 二维码替代通行</h3><p>不采集人脸、不进行生物特征比对。凭证校验有效时，通行结果与刷脸通道具有同等效力。</p></div>';
    }
    if (method === 'manual') {
      return '<div class="empty-state"><div class="empty-visual teal">' + icon('user') + '</div><h3>使用人工替代通道</h3><p>由工作人员核验凭证或身份，不采集人脸。关闭左侧“凭证校验有效”可以观察无效凭证被拒绝。</p></div>';
    }
    return '<div class="empty-state"><div class="empty-visual violet">' + icon('badge') + '</div><h3>等待一次门禁决策</h3><p>选择本人、冒名或灰区样本提交刷脸核验；也可以切到校园卡或人工通道，体验不刷脸时的同等通行结果。</p></div>';
  }

  function renderBEmpty(method) {
    if (!el.bResult) return;
    el.bResult.innerHTML = bEmptyHtml(method);
  }

  function setBMethod(method) {
    if (state.b.busy || ['face', 'card', 'manual'].indexOf(method) < 0) return;
    state.b.method = method;
    state.b.latest = null;
    var buttons = document.querySelectorAll('.method-tab');
    for (var i = 0; i < buttons.length; i += 1) {
      var active = buttons[i].getAttribute('data-method') === method;
      buttons[i].classList.toggle('is-active', active);
      buttons[i].setAttribute('aria-pressed', active ? 'true' : 'false');
    }
    el.bFaceOptions.hidden = method !== 'face';
    el.bAltOptions.hidden = method === 'face';
    var label = el.bRun.querySelector('span');
    if (label) label.textContent = method === 'face' ? '提交通行请求' : method === 'card' ? '使用校园卡 / 二维码通行' : '使用人工通道通行';
    renderBEmpty(method);
  }

  function nextActionLabel(code) {
    var labels = {
      open_gate: '打开闸机', contact_staff_or_correct_request: '联系工作人员或修正请求',
      manual_review: '转人工复核', submit_missing_consent: '补充单独同意', complete_manual_review: '完成人工复核'
    };
    return labels[code] || code || '—';
  }

  async function runBVerify() {
    if (state.mode !== 'online' || state.b.busy) return;
    var uid = el.bUser.value;
    if (!uid) { toast('请先选择声明身份。', 'error'); return; }
    var method = state.b.method;
    var body = { user_id: uid, method: method };
    if (method === 'face') {
      var sid = el.bSample.value;
      if (!sid) { toast('请选择现场探测样本。', 'error'); return; }
      body.sample_id = sid;
      body.consent = Boolean(el.bConsent.checked);
      body.notice = Boolean(el.bNotice.checked);
    } else {
      body.valid = Boolean(el.bValid.checked);
    }
    state.b.busy = true;
    setBusy(el.bRun, true);
    setBFormDisabled(true);
    try {
      var result = await api('/api/scheme-b/verify', { method: 'POST', body: body });
      state.b.latest = result;
      state.b.events = result.events || [];
      state.b.auditSummary = result.audit_summary || null;
      renderBDecision(result);
      renderAudit(state.b.events, state.b.auditSummary);
    } catch (error) {
      handleApiError(error);
    } finally {
      state.b.busy = false;
      if (state.mode === 'online') setBFormDisabled(false);
      setBusy(el.bRun, false);
    }
  }

  function renderBDecision(data) {
    if (!el.bResult || !data) return;
    var route = String(data.route || '');
    var granted = Boolean(data.granted);
    var blockedRoutes = ['consent_required', 'notice_required', 'purpose_out_of_scope', 'unknown_identity'];
    var tone = 'deny', toneClass = 'is-deny', title = '拒绝通行', iconName = 'x';
    if (route === 'manual_review') { tone = 'review'; toneClass = 'is-review'; title = '进入人工复核'; iconName = 'clock'; }
    else if (granted) { tone = 'accept'; toneClass = 'is-accept'; title = '允许通行'; iconName = 'check'; }
    else if (blockedRoutes.indexOf(route) >= 0) { tone = 'blocked'; toneClass = 'is-blocked'; title = '流程已阻断'; iconName = 'shield'; }
    var routeText = ROUTE_LABELS[route] || route || '未知路线';
    var score = data.score === null || data.score === undefined ? null : Number(data.score);
    var threshold = Number(data.threshold);
    var scoreHtml = '';
    if (score !== null && Number.isFinite(score)) {
      var scorePct = clamp(((score + 1) / 2) * 100, 0, 100);
      var thresholdPct = clamp(((threshold + 1) / 2) * 100, 0, 100);
      scoreHtml = '<div class="score-block ' + (granted ? '' : 'is-deny') + '">' +
        '<div class="score-top"><span>与声明身份本人模板的余弦相似度</span><strong>' + formatScore(score) + '</strong></div>' +
        '<div class="score-track"><div class="score-fill" style="--score:' + scorePct.toFixed(2) + '%"></div>' +
        '<div class="score-threshold" style="--threshold:' + thresholdPct.toFixed(2) + '%"><span>阈值 ' + formatThreshold(threshold) + '</span></div></div>' +
        '<div class="score-scale"><span>-1.0</span><span>0.0</span><span>+1.0</span></div></div>';
    }
    var reviewHtml = '';
    if (route === 'manual_review' && data.can_review) {
      reviewHtml = '<div class="review-actions"><p>该分数落在灰区 [' + formatThreshold(data.gray_zone_lower_bound) + ', ' + formatThreshold(threshold) + ')，系统不会自动放行。请选择复核结果：</p>' +
        '<button type="button" class="btn btn-teal" data-review="valid">凭证有效，复核通过</button>' +
        '<button type="button" class="btn btn-danger-soft" data-review="invalid">复核不通过</button></div>';
    }
    el.bResult.innerHTML =
      '<div class="decision-banner ' + toneClass + '"><div class="decision-icon">' + icon(iconName) + '</div>' +
        '<div class="decision-copy"><span class="decision-kicker">门禁决策 · ' + esc(routeText) + '</span><h3>' + esc(title) + '</h3><p>' + esc(data.reason || '') + '</p></div></div>' +
      scoreHtml +
      '<div class="decision-meta">' +
        '<div><span>本次分数</span><strong>' + (score === null ? '未产生' : formatScore(score)) + '</strong><small>' + (score === null ? '未启动人脸比对' : '阈值 ' + formatThreshold(threshold)) + '</small></div>' +
        '<div><span>决策代码</span><strong>' + esc(data.decision_code || '—') + '</strong><small>置信区间 ' + esc(data.confidence_band || '—') + '</small></div>' +
        '<div><span>生物识别处理</span><strong>' + (data.uses_biometrics ? '是' : '否') + '</strong><small>' + (data.uses_biometrics ? '仅比对声明身份 1 个模板' : '不采集、不比对') + '</small></div>' +
        '<div><span>处理步骤</span><strong>' + esc(data.required_steps) + ' 步</strong><small>下一步：' + esc(nextActionLabel(data.next_action)) + '</small></div>' +
      '</div>' +
      reviewHtml +
      '<div class="inline-message ' + (granted ? 'is-ok' : tone === 'review' ? 'is-warn' : 'is-danger') + '">' + icon(granted ? 'check' : tone === 'review' ? 'clock' : 'info') +
      '<span>声明身份 ' + esc(data.user_id) + (data.source_label ? ' · ' + esc(data.source_label) : '') + ' · 本次只比较 ' + esc(data.candidate_count) + ' 个本人模板（' + esc(data.comparison_scope || '1:1') + '），不进行全库身份搜索。</span></div>';
  }

  function formatAuditTime(iso) {
    if (!iso) return '—';
    var date = new Date(iso);
    if (Number.isNaN(date.getTime())) return String(iso);
    return date.toISOString().slice(11, 19) + ' UTC';
  }

  function renderAudit(events, summary) {
    if (!el.bAuditBody) return;
    var list = events || [];
    var total = summary && summary.total_events !== undefined && summary.total_events !== null ? summary.total_events : list.length;
    if (el.bAuditCount) el.bAuditCount.textContent = total + ' 条事件';
    if (!list.length) {
      el.bAuditBody.innerHTML = '<tr><td colspan="7" class="table-empty">尚未产生审计事件。提交一次通行请求后，这里会记录决策元数据。</td></tr>';
      return;
    }
    el.bAuditBody.innerHTML = list.map(function (event) {
      var token = String(event.subject_token || '');
      var route = ROUTE_LABELS[event.route] || event.route || '—';
      var granted = Boolean(event.granted);
      var bio = Boolean(event.uses_biometrics);
      var score = event.score === null || event.score === undefined ? '—' : formatScore(event.score);
      return '<tr><td>' + esc(formatAuditTime(event.created_at_utc)) + '</td>' +
        '<td><span title="' + esc(token) + '">' + esc(token.slice(0, 10)) + (token.length > 10 ? '…' : '') + '</span></td>' +
        '<td>' + esc(route) + '</td>' +
        '<td><span class="table-pill ' + (granted ? 'is-yes' : 'is-no') + '">' + (granted ? '允许' : '拒绝') + '</span></td>' +
        '<td><span class="table-pill ' + (bio ? 'is-neutral' : 'is-yes') + '">' + (bio ? '是' : '否') + '</span></td>' +
        '<td>' + esc(score) + '</td><td>' + esc(event.reason || '—') + '</td></tr>';
    }).join('');
  }

  async function loadBStatus() {
    if (state.mode !== 'online') return;
    try {
      var data = await api('/api/scheme-b/status');
      state.b.events = data.events || [];
      state.b.auditSummary = data.audit_summary || null;
      renderAudit(state.b.events, state.b.auditSummary);
    } catch (error) { handleApiError(error); }
  }

  async function handleReviewClick(event) {
    var button = event.target.closest ? event.target.closest('button[data-review]') : null;
    if (!button || !state.b.latest || state.b.busy) return;
    var eventId = state.b.latest.event_id;
    if (!eventId) { toast('当前灰区事件缺少有效编号，无法复核。', 'error'); return; }
    var valid = button.getAttribute('data-review') === 'valid';
    var buttons = el.bResult.querySelectorAll('button[data-review]');
    for (var i = 0; i < buttons.length; i += 1) buttons[i].disabled = true;
    button.classList.add('is-busy');
    state.b.busy = true;
    setBFormDisabled(true);
    try {
      var result = await api('/api/scheme-b/review', { method: 'POST', body: { event_id: eventId, valid: valid } });
      state.b.latest = result;
      state.b.events = result.events || [];
      state.b.auditSummary = result.audit_summary || null;
      renderBDecision(result);
      renderAudit(state.b.events, state.b.auditSummary);
      toast(valid ? '复核通过：已记录人工复核放行事件。' : '复核未通过：该请求已被拒绝并写入审计。', valid ? 'success' : 'info');
    } catch (error) {
      button.classList.remove('is-busy');
      for (var j = 0; j < buttons.length; j += 1) buttons[j].disabled = state.mode !== 'online';
      handleApiError(error);
    } finally {
      state.b.busy = false;
      if (state.mode === 'online') setBFormDisabled(false);
    }
  }

  /* ----------------------------------------------------------------- scheme C */
  function cipherNode(step, iconName, tone, title, detail) {
    return '<div class="cipher-node"><span class="cipher-step">' + step + '</span><span class="node-icon ' + tone + '">' + icon(iconName) + '</span><strong>' + esc(title) + '</strong><small>' + esc(detail) + '</small></div>';
  }

  function cipherLink() {
    return '<span class="cipher-link"><i></i>' + icon('chevron') + '</span>';
  }

  function defaultCPipelineHtml() {
    return cipherNode('01', 'lock', 'tone-blue', '终端加密', '尚未发起比对') + cipherLink() +
      cipherNode('02', 'server', 'tone-teal', '服务端密态内积', '公开上下文 · 无私钥') + cipherLink() +
      cipherNode('03', 'cpu', 'tone-violet', '返回分数密文', '服务端无法解密') + cipherLink() +
      cipherNode('04', 'key', 'tone-blue', '终端解密', '明文分数只在终端出现');
  }

  function cEmptyHtml() {
    return '<div class="empty-state"><div class="empty-visual teal">' + icon('lock') + '</div><h3>等待一次密态比对</h3><p>选择身份和查询样本后发起比对。若后端为 TenSEAL-CKKS，将展示密文载荷、加解密耗时、服务端耗时与私钥隔离核验。</p></div>';
  }

  function setCFormDisabled(disabled) {
    if (el.cUser) el.cUser.disabled = disabled;
    if (el.cSample) el.cSample.disabled = disabled;
  }

  function populateCSamples() {
    if (!el.cUser || !el.cSample) return;
    setSelectOptions(el.cSample, crossSampleGroups(el.cUser.value, false));
  }

  function resetCResult() {
    state.c.result = null;
    if (el.cResult) el.cResult.innerHTML = cEmptyHtml();
    if (el.cPipeline) {
      el.cPipeline.className = 'cipher-pipeline';
      el.cPipeline.innerHTML = defaultCPipelineHtml();
    }
    renderCBackendBadge();
    renderOverviewCState();
  }

  async function runCCompare() {
    if (state.mode !== 'online' || state.c.busy) return;
    var uid = el.cUser.value;
    var sid = el.cSample.value;
    if (!uid || !sid) { toast('请先选择模板所属身份和查询样本。', 'error'); return; }
    state.c.busy = true;
    setBusy(el.cRun, true);
    setCFormDisabled(true);
    el.cResult.innerHTML = '<div class="loading-state"><span class="spinner"></span><span>正在执行相似度比对；真实 CKKS 首次运行可能需要数秒…</span></div>';
    try {
      var result = await api('/api/scheme-c/compare', { method: 'POST', body: { user_id: uid, sample_id: sid } });
      state.c.result = result;
      renderCResult(result);
      renderCPipeline(result);
      renderCBackendBadge();
      renderOverviewCState();
    } catch (error) {
      if (state.c.result) renderCResult(state.c.result); else el.cResult.innerHTML = cEmptyHtml();
      handleApiError(error);
    } finally {
      state.c.busy = false;
      if (state.mode === 'online') setCFormDisabled(false);
      setBusy(el.cRun, false);
    }
  }

  function miniMetric(label, value, small) {
    return '<div class="mini-metric"><span>' + esc(label) + '</span><strong>' + esc(value) + '</strong><small>' + esc(small || '') + '</small></div>';
  }

  function boundaryItem(passed, label) {
    var cls = passed === true ? '' : passed === false ? ' is-bad' : '';
    var iconName = passed === true ? 'check' : passed === false ? 'x' : 'info';
    return '<span class="boundary-item' + cls + '">' + icon(iconName) + '<span>' + esc(label) + '</span></span>';
  }

  function hexPreview(hex) {
    return String(hex || '').replace(/(..)/g, '$1 ').trim().toUpperCase();
  }

  function renderCResult(data) {
    if (!el.cResult) return;
    if (!data) { el.cResult.innerHTML = cEmptyHtml(); return; }
    var secure = Boolean(data.is_secure);
    if (secure) {
      var secureScore = clamp(((Number(data.score) + 1) / 2) * 100, 0, 100);
      var secureThreshold = clamp(((Number(data.threshold) + 1) / 2) * 100, 0, 100);
      var boundaryPass = data.server_has_secret_key === false ? true : data.server_has_secret_key === true ? false : null;
      var decryptPass = data.server_can_decrypt === false ? true : data.server_can_decrypt === true ? false : null;
      var boundaryBadge = data.boundary_verified === true ? '<span class="tag tag-success">私钥隔离验证通过</span>' :
        data.boundary_verified === false ? '<span class="tag tag-danger">边界核验未通过</span>' : '<span class="tag tag-neutral">未返回边界字段</span>';
      var metrics = [
        miniMetric('服务端密态内积', formatMs(data.server_ms), '公开上下文，只做密文运算'),
        miniMetric('端到端总耗时', formatMs(data.total_ms), '包含加密、内积与解密'),
        miniMetric('终端加密耗时', formatMs(data.encrypt_ms), '查询特征在终端加密'),
        miniMetric('终端解密耗时', formatMs(data.decrypt_ms), '明文分数只在终端解出'),
        miniMetric('查询密文载荷', formatBytes(data.query_ciphertext_bytes), '本次查询上传的密文'),
        miniMetric('模板密文载荷', formatBytes(data.template_ciphertext_bytes), data.template_reused ? '模板密文已缓存复用' : '本次登记模板密文'),
        miniMetric('分数密文载荷', formatBytes(data.score_ciphertext_bytes), '服务端返回的分数密文'),
        miniMetric('密文总载荷', formatBytes(data.artifact_bytes), '后端返回的总密文字节数')
      ].join('');
      el.cResult.innerHTML =
        '<div class="backend-banner is-secure"><div class="backend-icon">' + icon('shield') + '</div>' +
          '<div class="backend-copy"><p class="eyebrow">COMPARISON RESULT · ' + esc(data.backend) + '</p><h3>本次为真实 CKKS 密态计算</h3><p>' + esc(data.note || '') + '</p></div></div>' +
        '<div class="cipher-score-wrap"><div class="cipher-score-main"><div class="score-top"><span>解密后的相似度</span><strong>' + formatScore(data.score) + '</strong>' +
          '<span class="decision-badge ' + (data.accepted ? 'is-accept' : 'is-deny') + '">' + (data.accepted ? '达到阈值 · 通过' : '低于阈值 · 拒绝') + '</span></div>' +
          '<div class="score-block ' + (data.accepted ? '' : 'is-deny') + '"><div class="score-track"><div class="score-fill" style="--score:' + secureScore.toFixed(2) + '%"></div>' +
          '<div class="score-threshold" style="--threshold:' + secureThreshold.toFixed(2) + '%"><span>阈值 ' + formatThreshold(data.threshold) + '</span></div></div>' +
          '<div class="score-scale"><span>-1.0</span><span>0.0</span><span>+1.0</span></div></div></div>' +
          '<div class="cipher-score-side"><span>统一阈值</span><strong>' + formatThreshold(data.threshold) + '</strong><span>数据来源 · ' + esc(data.source_label || '合成演示身份') + ' · 查询条件 · ' + esc(data.condition_label || CONDITION_LABELS[data.sample_condition] || '') + '</span></div></div>' +
        '<div class="mini-grid">' + metrics + '</div>' +
        '<div class="boundary-box"><div class="boundary-head"><strong>密态边界核验 · 服务端视角</strong>' + boundaryBadge + '</div><div class="boundary-list">' +
          boundaryItem(boundaryPass, boundaryPass === true ? '服务端上下文不含私钥' : boundaryPass === false ? '边界核验异常：服务端含私钥' : '服务端私钥状态未返回') +
          boundaryItem(decryptPass, decryptPass === true ? '服务端无法解密分数密文' : decryptPass === false ? '边界核验异常：服务端可解密' : '服务端解密能力未返回') +
          '<span class="boundary-item">' + icon(data.template_reused ? 'refresh' : 'lock') + '<span>' + (data.template_reused ? '本次复用已注册的模板密文' : '本次登记模板密文') + '</span></span>' +
        '</div></div>' +
        (data.preview_hex ? '<div class="cipher-preview"><span>服务器视角 · 密文预览（十六进制）</span><code>' + esc(hexPreview(data.preview_hex)) + '</code></div>' : '');
    } else {
      var simScore = clamp(((Number(data.score) + 1) / 2) * 100, 0, 100);
      var simThreshold = clamp(((Number(data.threshold) + 1) / 2) * 100, 0, 100);
      var simMetrics = [
        miniMetric('本地明文相似度', formatScore(data.score), '模拟器直接计算明文余弦'),
        miniMetric('本地计算耗时', formatMs(data.server_ms), '未进行密态内积'),
        miniMetric('端到端耗时', formatMs(data.total_ms), '仅本地明文计算'),
        miniMetric('密文载荷', '未产生', '未生成任何密文'),
        miniMetric('当前后端', data.backend, '非加密模拟器'),
        miniMetric('是否真实加密', '否', '不能作为密态隐私证据')
      ].join('');
      el.cResult.innerHTML =
        '<div class="backend-banner is-simulated"><div class="backend-icon">' + icon('alert') + '</div>' +
          '<div class="backend-copy"><p class="eyebrow">COMPARISON RESULT · ' + esc(data.backend) + '</p><h3>本次为本地明文模拟</h3><p>' + esc(data.note || '') + '</p></div></div>' +
        '<div class="cipher-score-wrap"><div class="cipher-score-main"><div class="score-top"><span>本地明文相似度</span><strong>' + formatScore(data.score) + '</strong>' +
          '<span class="decision-badge ' + (data.accepted ? 'is-accept' : 'is-deny') + '">' + (data.accepted ? '达到阈值 · 通过' : '低于阈值 · 拒绝') + '</span></div>' +
          '<div class="score-block ' + (data.accepted ? '' : 'is-deny') + '"><div class="score-track"><div class="score-fill" style="--score:' + simScore.toFixed(2) + '%"></div>' +
          '<div class="score-threshold" style="--threshold:' + simThreshold.toFixed(2) + '%"><span>阈值 ' + formatThreshold(data.threshold) + '</span></div></div>' +
          '<div class="score-scale"><span>-1.0</span><span>0.0</span><span>+1.0</span></div></div></div>' +
          '<div class="cipher-score-side"><span>统一阈值</span><strong>' + formatThreshold(data.threshold) + '</strong><span>数据来源 · ' + esc(data.source_label || '合成演示身份') + ' · 查询条件 · ' + esc(data.condition_label || CONDITION_LABELS[data.sample_condition] || '') + '</span></div></div>' +
        '<div class="mini-grid">' + simMetrics + '</div>' +
        '<div class="inline-message is-warn">' + icon('alert') + '<span>当前后端没有执行任何加密，也没有产生密文。本次结果只用于跑通流程，不能作为密态隐私保护效果的实验证据。安装 TenSEAL 后重新发起比对可查看真实密态流程。</span></div>';
    }
  }

  function renderCPipeline(data) {
    if (!el.cPipeline || !data) return;
    if (data.is_secure) {
      el.cPipeline.className = 'cipher-pipeline is-secure';
      el.cPipeline.innerHTML =
        cipherNode('01', 'lock', 'tone-blue', '终端加密', '查询密文 ' + formatBytes(data.query_ciphertext_bytes) + ' · ' + formatMs(data.encrypt_ms)) + cipherLink() +
        cipherNode('02', 'server', 'tone-teal', '服务端密态内积', formatMs(data.server_ms) + ' · 模板密文 ' + formatBytes(data.template_ciphertext_bytes)) + cipherLink() +
        cipherNode('03', 'cpu', 'tone-violet', '返回分数密文', '载荷 ' + formatBytes(data.score_ciphertext_bytes) + ' · 服务端无私钥') + cipherLink() +
        cipherNode('04', 'key', 'tone-blue', '终端解密', formatMs(data.decrypt_ms) + ' · 明文分数 ' + formatScore(data.score));
    } else {
      el.cPipeline.className = 'cipher-pipeline is-simulated';
      el.cPipeline.innerHTML =
        cipherNode('01', 'scan', 'tone-amber', '本地明文输入', '合成向量直接进入本地模拟器') + cipherLink() +
        cipherNode('02', 'cpu', 'tone-amber', '本地余弦计算', formatMs(data.server_ms) + ' · 未使用密文') + cipherLink() +
        cipherNode('03', 'alert', 'tone-amber', '直接返回明文', '未产生任何分数密文') + cipherLink() +
        cipherNode('04', 'eye-off', 'tone-slate', '无密文可解密', '没有密态处理发生');
    }
  }

  /* --------------------------------------------------------------- evaluation */
  async function loadEvaluation() {
    try {
      var payload = await api('/api/evaluation');
      state.evaluation = payload.data || null;
      state.evaluationSource = 'api-evaluation';
      renderEvaluation();
    } catch (error) {
      if (error && error.status === 404) {
        state.evaluation = null;
        state.evaluationSource = 'missing';
        renderEvaluation();
      } else { handleApiError(error); }
    }
  }

  function evalMetricCell(value, kind) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '<td class="cell-muted">—</td>';
    var v = Number(value);
    var cls;
    if (kind === 'higher') cls = v >= 0.98 ? 'cell-good' : v >= 0.9 ? 'cell-warn' : 'cell-bad';
    else if (kind === 'lower') cls = v <= 0.005 ? 'cell-good' : v <= 0.09 ? 'cell-warn' : 'cell-bad';
    else cls = 'cell-num';
    return '<td class="' + cls + '">' + formatPercent(v, 2) + '</td>';
  }

  function evalNumberCell(value) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '<td class="cell-muted">—</td>';
    return '<td class="cell-num">' + esc(value) + '</td>';
  }

  function evalBoolCell(value, mode) {
    if (value === null || value === undefined) return '<td class="cell-muted">不适用</td>';
    if (mode === 'badTrue') return '<td class="' + (value ? 'cell-bad' : 'cell-good') + '">' + (value ? '是' : '否') + '</td>';
    if (mode === 'revocable') return '<td class="' + (value ? 'cell-good' : 'cell-muted') + '">' + (value ? '支持' : '不支持') + '</td>';
    return '<td class="' + (value ? 'cell-good' : 'cell-muted') + '">' + (value ? '是' : '否') + '</td>';
  }

  function renderEvaluation() {
    if (!el.evalContent) return;
    var ev = state.evaluation;
    if (!ev || !ev.schemes) {
      el.evalContent.innerHTML = '<div class="panel"><div class="empty-state"><div class="empty-visual">' + icon('chart') + '</div>' +
        '<h3>尚未找到统一评测快照</h3><p>项目中没有可读取的 <code>results/evaluation.json</code>。你仍然可以使用前面的实时识别、模板撤销与替代通道功能；生成评测文件后刷新本地服务即可查看。</p></div></div>';
      return;
    }
    var meta = ev.metadata || {};
    var schemes = ev.schemes || {};
    var defs = [
      { key: 'baseline', name: '原方案 1:N', cls: 'scheme-baseline', shortCls: '' },
      { key: 'scheme_a', name: '方案 A', cls: 'scheme-a', shortCls: 'is-a' },
      { key: 'scheme_b', name: '方案 B', cls: 'scheme-b', shortCls: 'is-b' },
      { key: 'scheme_c', name: '方案 C', cls: 'scheme-c', shortCls: 'is-c' }
    ];
    var parts = {};
    defs.forEach(function (item) {
      var raw = schemes[item.key] || {};
      parts[item.key] = {
        raw: raw, te: raw.task_effect || {}, privacy: raw.privacy || {},
        fairness: raw.fairness || {}, cost: raw.cost || {}
      };
    });
    var offline = state.evaluationSource === 'file-snapshot' || state.evaluationSource === 'offline-snapshot';
    var sourceLabel = offline ? '离线预览副本' : state.evaluationSource === 'api-evaluation' ? 'GET /api/evaluation' : 'overview 返回的已有快照';

    var accRows = defs.map(function (item) {
      var value = parts[item.key].te.balanced_accuracy;
      var width = value === null || value === undefined ? 0 : clamp(Number(value) * 100, 0, 100);
      return '<div class="bar-row ' + item.cls + '"><div class="bar-head"><span class="bar-label"><i></i>' + item.name + '</span><span class="bar-value">' + formatPercent(value, 1) + '</span></div>' +
        '<div class="bar-track"><div class="bar-fill" style="width:' + width.toFixed(1) + '%"></div></div></div>';
    }).join('');
    var maxLog = 1;
    defs.forEach(function (item) {
      var lat = Number(parts[item.key].cost.avg_latency_ms);
      if (Number.isFinite(lat)) maxLog = Math.max(maxLog, Math.log10(1 + Math.max(0, lat) * 1000));
    });
    var latencyRows = defs.map(function (item) {
      var lat = parts[item.key].cost.avg_latency_ms;
      var has = lat !== null && lat !== undefined && Number.isFinite(Number(lat));
      var width = has ? clamp(Math.log10(1 + Math.max(0, Number(lat)) * 1000) / maxLog * 100, 4, 100) : 0;
      return '<div class="bar-row ' + item.cls + '"><div class="bar-head"><span class="bar-label"><i></i>' + item.name + '</span><span class="bar-value">' + formatMs(lat) + '</span></div>' +
        '<div class="bar-track"><div class="bar-fill" style="width:' + width.toFixed(1) + '%"></div></div></div>';
    }).join('');

    var tableRows = [
      ['任务成功率', defs.map(function (d) { return evalMetricCell(parts[d.key].te.task_success_rate, 'higher'); }).join('')],
      ['平衡准确率', defs.map(function (d) { return evalMetricCell(parts[d.key].te.balanced_accuracy, 'higher'); }).join('')],
      ['FAR · 误接受率', defs.map(function (d) { return evalMetricCell(parts[d.key].te.far, 'lower'); }).join('')],
      ['FRR · 误拒绝率', defs.map(function (d) { return evalMetricCell(parts[d.key].te.frr, 'lower'); }).join('')],
      ['AUC', defs.map(function (d) { return evalMetricCell(parts[d.key].te.auc, 'higher'); }).join('')],
      ['Rank-1 准确率', defs.map(function (d) {
        var v = parts[d.key].te.rank1_accuracy;
        if (v === null || v === undefined) return '<td class="cell-muted">—（1:1 不适用）</td>';
        return evalMetricCell(v, 'higher');
      }).join('')],
      ['平均单次延迟', defs.map(function (d) { return '<td class="cell-num">' + formatMs(parts[d.key].cost.avg_latency_ms) + '</td>'; }).join('')],
      ['模板载荷', defs.map(function (d) { return '<td class="cell-num">' + formatBytes(parts[d.key].cost.template_bytes) + '</td>'; }).join('')],
      ['识别范围', defs.map(function (d) { return '<td class="cell-text">' + esc(parts[d.key].privacy.identification_scope || '—') + '</td>'; }).join('')],
      ['原始明文特征入库', defs.map(function (d) { return evalBoolCell(parts[d.key].privacy.raw_enrollment_stored, 'badTrue'); }).join('')],
      ['服务端可见明文模板', defs.map(function (d) { return evalBoolCell(parts[d.key].privacy.server_sees_plaintext_template, 'badTrue'); }).join('')],
      ['支持密钥销毁撤销', defs.map(function (d) { return evalBoolCell(parts[d.key].privacy.revocable_by_key_destroy, 'revocable'); }).join('')],
      ['真实密态计算证据', defs.map(function (d) {
        var value = parts[d.key].privacy.real_encryption_evidence;
        if (value === true) return '<td class="cell-good">已启用</td>';
        if (value === false) return '<td class="cell-warn">未启用</td>';
        return '<td class="cell-muted">不适用</td>';
      }).join('')]
    ].map(function (row) { return '<tr><td>' + esc(row[0]) + '</td>' + row[1] + '</tr>'; }).join('');

    var headers = defs.map(function (item) {
      return '<th><span class="scheme-head ' + item.shortCls + '"><i></i>' + esc(item.name) + '</span></th>';
    }).join('');
    var warning = meta.warning || '合成演示数据仅用于验证框架和指标口径，不可作为正式实验结论。';
    var isSynthetic = Boolean(meta.is_synthetic);
    var sourceText;
    if (isSynthetic) {
      sourceText = offline ?
        '当前为离线评测快照（打包时复制自 results/evaluation.json），不会在页面内重新运行评测。统一评测中的方案 A 为合成冒烟结果，LFW 实测请看“实验报告”。' :
        '本页读取已有 results/evaluation.json 快照，不在请求中重新运行评测。统一评测中的方案 A 为合成冒烟结果，LFW 实测请看“实验报告”。';
    } else {
      sourceText = offline ?
        '当前为离线 LFW 实测快照（打包时复制自 results/lfw_evaluation.json），不会在页面内重新运行评测。数据为 LFW-deepfunneled 公开照片 + ArcFace R50；方案 C 使用真实 TenSEAL-CKKS。' :
        '本页读取已有 LFW 真实评测结果，不在请求中重新运行评测。数据为 LFW-deepfunneled 公开照片 + ArcFace R50；方案 C 使用真实 TenSEAL-CKKS。';
    }

    el.evalContent.innerHTML =
      '<div class="notice ' + (isSynthetic ? 'notice-amber' : 'notice-blue') + '">' + icon('alert') + '<p><strong>' + (isSynthetic ? '合成评测快照' : 'LFW 真实测量快照') + '</strong>' + esc(warning) + '</p></div>' +
      '<div class="eval-meta-grid">' +
        '<div class="eval-meta-card"><span>评测数据集</span><strong>' + (isSynthetic ? '合成 Embedding' : esc(meta.dataset || 'LFW-deepfunneled')) + '</strong><small>' + esc(meta.dataset || '—') + '</small></div>' +
        '<div class="eval-meta-card"><span>注册身份</span><strong>' + esc(meta.n_identities == null ? '—' : meta.n_identities) + '</strong><small>' + (isSynthetic ? '合成身份数' : '测试集注册身份数') + '</small></div>' +
        '<div class="eval-meta-card"><span>评测探测样本</span><strong>' + esc(meta.n_genuine_probes == null ? '—' : meta.n_genuine_probes) + ' + ' + esc(meta.n_intruder_probes == null ? '—' : meta.n_intruder_probes) + '</strong><small>' + (isSynthetic ? '真实样本 + 冒名样本' : 'LFW 真人 probes + 冒名 probes') + '</small></div>' +
        '<div class="eval-meta-card"><span>各方案阈值</span><strong>' + esc(meta.threshold_summary || formatThreshold(meta.threshold)) + '</strong><small>' + esc(meta.threshold_note || ('DEMO_SEED ' + (meta.seed == null ? '—' : meta.seed))) + '</small></div>' +
      '</div>' +
      '<div class="eval-chart-grid">' +
        '<article class="panel eval-chart-card"><div class="panel-head"><div><p class="eyebrow">TASK EFFECT</p><h3>平衡准确率</h3><p class="panel-subtitle">' + (isSynthetic ? '越高越好 · 同一合成测试集上的整体判别能力' : '越高越好 · 同一 LFW 测试集上的整体判别能力') + '</p></div><span class="tag tag-blue">统一口径</span></div><div class="bar-list">' + accRows + '</div></article>' +
        '<article class="panel eval-chart-card"><div class="panel-head"><div><p class="eyebrow">LATENCY</p><h3>平均单次延迟</h3><p class="panel-subtitle">对数刻度 · 同时呈现微秒与毫秒级耗时</p></div><span class="tag tag-slate">计算成本</span></div><div class="bar-list">' + latencyRows + '</div></article>' +
      '</div>' +
      '<article class="panel eval-table-panel"><div class="panel-head"><div><p class="eyebrow">COMPARISON MATRIX</p><h3>任务效果 · 隐私属性 · 成本对照</h3><p class="panel-subtitle">颜色仅用于辅助阅读：绿色表示该行更理想，黄色提示需权衡，红色表示风险或代价较高。</p></div><span class="tag tag-neutral">' + (offline ? '离线副本' : '已有结果') + '</span></div>' +
        '<div class="table-scroll"><table class="data-table eval-table"><thead><tr><th>指标口径</th>' + headers + '</tr></thead><tbody>' + tableRows +
        '<tr class="table-note-row"><td>数据口径</td><td colspan="4">' + (isSynthetic ? '本表为统一合成评测快照：方案 A / B 的合成冒烟结果与方案 A 的 LFW 历史实测结果分开展示，避免混用。' : '本表为 LFW-deepfunneled 公开照片真实测量：ArcFace R50 512 维；各方案阈值仅在验证集选择后冻结；测试集 120 个已注册身份（460 真人 probes）+ 60 个冒名身份（293 冒名 probes）；C 为真实 TenSEAL-CKKS。') + '</td></tr></tbody></table></div></article>' +
      '<div class="eval-footnote">' + icon('info') + '<span>' + esc(sourceText) + ' 来源标记：' + esc(sourceLabel) + '。' + (isSynthetic ? '方案 C 的密态证据仅在真实 TenSEAL 后端运行时成立，实时页面会单独声明本次后端。' : '方案 C 已在 faceid311 + TenSEAL 0.3.18 环境中使用真实 CKKS 测量。') + '</span></div>';
  }

  /* ------------------------------------------------------------------ reports */
  function renderReportsOffline() {
    state.reports = null;
    state.reportActive = null;
    if (el.reportDownload) el.reportDownload.disabled = true;
    if (el.reportTabs) el.reportTabs.innerHTML = '';
    if (el.reportContent) {
      el.reportContent.innerHTML = '<div class="panel"><div class="empty-state"><div class="empty-visual">' + icon('file') + '</div>' +
        '<h3>实验报告摘要需要本地服务</h3><p>直接打开 index.html 时只提供统一评测离线快照。双击“启动网站.bat”或运行 HTML/server.py 后刷新页面，即可读取三位成员 evidence JSON 的脱敏摘要。</p></div></div>';
    }
  }

  async function loadReports() {
    try {
      state.reports = await api('/api/reports');
      if (!state.reports.available) {
        renderReportsUnavailable('未找到可读取的成员证据文件。');
        return;
      }
      renderReportTabs();
    } catch (error) {
      handleApiError(error);
      renderReportsUnavailable('读取实验报告摘要失败。');
    }
  }

  function renderReportsUnavailable(message) {
    if (el.reportTabs) el.reportTabs.innerHTML = '';
    if (el.reportDownload) el.reportDownload.disabled = true;
    if (el.reportContent) {
      el.reportContent.innerHTML = '<div class="panel"><div class="empty-state"><div class="empty-visual">' + icon('file') + '</div>' +
        '<h3>暂时无法展示实验报告</h3><p>' + esc(message || '请确认本地服务正常运行，且项目 evidence 文件存在。') + '</p></div></div>';
    }
  }

  function renderReportTabs() {
    if (!el.reportTabs || !state.reports) return;
    var reports = state.reports.reports || [];
    var available = reports.filter(function (r) { return r.available; });
    if (!available.length) { renderReportsUnavailable('未找到可读取的成员证据文件。'); return; }
    if (!state.reportActive || !reports.some(function (r) { return r.id === state.reportActive && r.available; })) {
      state.reportActive = available[0].id;
    }
    el.reportTabs.innerHTML = reports.map(function (report) {
      var active = report.id === state.reportActive && report.available;
      return '<button type="button" class="report-tab ' + (active ? 'is-active' : '') + '" data-report="' + esc(report.id) + '" role="tab" aria-selected="' + (active ? 'true' : 'false') + '"' + (!report.available ? ' disabled' : '') + '>' +
        '<span class="report-letter">' + esc(report.member) + '</span><span class="report-tab-copy"><strong>' + esc(report.title || report.member) + '</strong><small>' + esc(report.dataset_badge || report.note || '证据缺失') + '</small></span></button>';
    }).join('');
    if (el.reportDownload) el.reportDownload.disabled = false;
    var current = reports.filter(function (r) { return r.id === state.reportActive; })[0];
    if (current) renderReportCard(current);
  }

  function selectReport(id) {
    if (!state.reports) return;
    var report = (state.reports.reports || []).filter(function (item) { return item.id === id && item.available; })[0];
    if (!report) return;
    state.reportActive = id;
    renderReportTabs();
  }

  function renderReportCard(report) {
    if (!el.reportContent) return;
    var metrics = (report.metrics || []).map(function (metric) {
      return '<div class="report-metric"><span>' + esc(metric.label) + '</span><strong>' + esc(formatByKind(metric.value, metric.format)) + '</strong></div>';
    }).join('');
    var sections = (report.sections || []).map(function (section) {
      var rows = (section.rows || []).map(function (row) {
        var valueHtml;
        if (row.format === 'boolean') {
          valueHtml = '<dd class="is-bool ' + (row.value ? 'is-pass' : 'is-fail') + '">' + (row.value ? '通过' : '未通过') + '</dd>';
        } else {
          valueHtml = '<dd>' + esc(formatByKind(row.value, row.format)) + '</dd>';
        }
        return '<div class="detail-row"><dt>' + esc(row.label) + '</dt>' + valueHtml + '</div>';
      }).join('');
      return '<section class="report-section"><h4>' + esc(section.title) + '</h4>' + (section.caption ? '<p>' + esc(section.caption) + '</p>' : '') + '<dl class="detail-list">' + rows + '</dl></section>';
    }).join('');
    var checks = report.checks || [];
    var passed = checks.filter(function (check) { return check.passed; }).length;
    var checksHtml = checks.length ? '<div class="report-checks"><div class="report-checks-title"><h4>证据自动检查</h4><span>' + passed + ' / ' + checks.length + ' 项通过</span></div><div class="report-check-grid">' +
      checks.map(function (check) {
        return '<div class="report-check ' + (check.passed ? 'is-pass' : 'is-fail') + '">' + icon(check.passed ? 'check' : 'x') + '<span>' + esc(check.label) + '</span></div>';
      }).join('') + '</div></div>' : '';
    var synthetic = Boolean(report.is_synthetic);
    var tagClass = synthetic ? 'tag-amber' : 'tag-teal';
    el.reportContent.innerHTML =
      '<article class="report-card" role="tabpanel">' +
        '<div class="report-top"><div class="report-member-mark">' + esc(report.member) + '</div>' +
          '<div class="report-title-wrap"><div class="report-title-row"><h3>' + esc(report.title) + '</h3></div><p class="report-subtitle">' + esc(report.subtitle || '') + ' · 数据集 ' + esc(report.dataset || '—') + '</p></div>' +
          '<div class="report-tag-row"><span class="tag ' + tagClass + '">' + esc(report.dataset_badge || '') + '</span><span class="tag tag-slate">' + esc(report.tag || '历史证据') + '</span></div></div>' +
        '<div class="notice ' + (synthetic ? 'notice-amber' : 'notice-blue') + ' report-warning">' + icon(synthetic ? 'alert' : 'check') + '<p><strong>数据口径</strong>' + esc(report.warning || '') + '</p></div>' +
        '<div class="report-metrics">' + metrics + '</div>' +
        '<div class="report-sections">' + sections + '</div>' +
        checksHtml +
        '<div class="report-source"><span>来源 <code>' + esc(report.source || '—') + '</code></span><span>' + esc(report.note || '') + '</span></div>' +
      '</article>';
  }

  function downloadJson(filename, payload) {
    var blob = new Blob([JSON.stringify(payload, null, 2) + '\n'], { type: 'application/json;charset=utf-8' });
    var url = URL.createObjectURL(blob);
    var link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.setTimeout(function () { URL.revokeObjectURL(url); }, 900);
  }

  function dateStamp() {
    var now = new Date();
    function pad(n) { return String(n).padStart(2, '0'); }
    return '' + now.getFullYear() + pad(now.getMonth() + 1) + pad(now.getDate());
  }

  function downloadReports() {
    if (!state.reports || !state.reports.available) { toast('当前没有可导出的脱敏报告摘要。', 'error'); return; }
    downloadJson('faceid-sanitized-evidence-' + dateStamp() + '.json', {
      project: 'EXP5 T1 校园人脸识别门禁系统', exported_at: new Date().toISOString(),
      note: state.reports.note, reports: state.reports.reports
    });
    toast('已导出脱敏证据摘要 JSON（不含原图、明文向量或密钥）。', 'success');
  }

  function downloadEvaluation() {
    if (!state.evaluation) { toast('当前没有可导出的评测快照。', 'error'); return; }
    downloadJson('faceid-evaluation-snapshot-' + dateStamp() + '.json', {
      project: 'EXP5 T1 校园人脸识别门禁系统', exported_at: new Date().toISOString(),
      mode: state.mode === 'online' ? 'existing evaluation snapshot' : 'offline visualization snapshot',
      source: 'results/evaluation.json', evaluation: state.evaluation
    });
    toast('已导出当前展示的评测快照。', 'success');
  }

  function handleExport() {
    if (state.reports && state.reports.available) downloadReports();
    else if (state.evaluation) downloadEvaluation();
    else toast('暂无可导出的摘要。', 'error');
  }

  /* --------------------------------------------------------------- combined */
  function populateComboSamples() {
    if (!el.comboUser || !el.comboSample) return;
    setSelectOptions(el.comboSample, crossSampleGroups(el.comboUser.value, true));
  }

  function clearCombinedDecision() {
    state.combo.latest = null;
    if (state.combo.status) renderCombined(state.combo.status);
  }

  function renderCombined(data) {
    if (!data) return;
    var active = Boolean(data.active);
    var route = data.route || '';
    var hasDecision = Boolean(route);
    if (el.comboStatusBadge) {
      el.comboStatusBadge.textContent = active ? '组合链路活动' : '组合链路已撤销';
      el.comboStatusBadge.className = 'tag ' + (active ? 'tag-success' : 'tag-amber');
    }
    if (el.comboTemplateState) {
      el.comboTemplateState.textContent = active ? '活动' : '已撤销';
      setMetricClass(el.comboTemplateState, active ? 'is-ok' : 'is-bad');
    }
    if (el.comboKeyVersion) {
      el.comboKeyVersion.textContent = active && data.version !== null && data.version !== undefined ? 'v' + data.version : '已销毁';
      setMetricClass(el.comboKeyVersion, active ? 'is-ok' : 'is-bad');
    }
    if (el.comboThreshold) el.comboThreshold.textContent = formatThreshold(data.threshold);
    if (el.comboResult) {
      var resultText = !hasDecision ? (active ? '就绪' : '已撤销') :
        data.granted ? '允许通行' : route === 'manual_review' ? '人工复核' : route === 'identity_revoked' ? '联动阻断' : '拒绝';
      el.comboResult.textContent = resultText;
      setMetricClass(el.comboResult, data.granted ? 'is-ok' : route === 'manual_review' ? 'is-warn' : 'is-bad');
    }
    if (el.comboScoreLabel) {
      el.comboScoreLabel.textContent = hasDecision
        ? (data.score === null || data.score === undefined ? '未得到相似度分数' : '相似度 ' + formatScore(data.score))
        : '等待运行组合核验';
    }
    if (el.comboScopeNote) el.comboScopeNote.textContent = data.history_note || '撤销与重签仅作用于网页进程内组合状态，不修改真实照片库文件。';

    if (el.comboNodeB) {
      setMetricClass(el.comboNodeB, active ? 'is-active' : 'is-revoked');
      if (el.comboNodeBMeta) el.comboNodeBMeta.textContent = '声明身份 · ' + (data.b && data.b.comparison_scope ? data.b.comparison_scope : '1:1');
    }
    if (el.comboNodeA) {
      setMetricClass(el.comboNodeA, active ? 'is-active' : 'is-revoked');
      if (el.comboNodeAMeta) el.comboNodeAMeta.textContent = active ? '密钥 v' + data.version + ' · 可用' : '密钥已销毁 · 不可用';
    }
    if (el.comboNodeC) {
      setMetricClass(el.comboNodeC, active ? 'is-active' : 'is-revoked');
      var cResult = data.c_result || null;
      if (el.comboNodeCMeta) el.comboNodeCMeta.textContent = cResult
        ? (cResult.is_secure ? '密文内积 · 服务端不可解密' : cResult.backend + ' · 未加密')
        : (data.c && data.c.initialized ? (data.c.backend || '已初始化') : '首次核验时初始化');
    }
    if (el.comboNodeResult) {
      setMetricClass(el.comboNodeResult, hasDecision ? (data.granted ? 'is-active' : 'is-denied') : (active ? 'is-active' : 'is-revoked'));
      var strong = el.comboNodeResult.querySelector('strong');
      if (strong) strong.textContent = hasDecision ? (data.granted ? '允许通行' : route === 'manual_review' ? '人工复核' : route === 'identity_revoked' ? '联动阻断' : '拒绝') : (active ? '就绪' : '已撤销');
      if (el.comboNodeResultMeta) el.comboNodeResultMeta.textContent = hasDecision ? (data.score === null || data.score === undefined ? '未启动人脸比对' : '相似度 ' + formatScore(data.score)) : (active ? '等待核验' : '人脸核验被阻断');
    }
    if (el.comboExplanation) {
      if (hasDecision) {
        var tone = data.granted ? 'is-ok' : route === 'manual_review' ? 'is-warn' : 'is-danger';
        el.comboExplanation.className = 'inline-message ' + tone;
        el.comboExplanation.innerHTML = icon(data.granted ? 'check' : route === 'manual_review' ? 'clock' : 'shield') + '<span>' + esc(data.reason || '') + '</span>';
      } else {
        el.comboExplanation.className = 'inline-message';
        el.comboExplanation.innerHTML = icon('info') + '<span>' + esc(data.message || '组合链路状态已刷新。') + '</span>';
      }
    }
    if (el.comboCDetails) {
      if (cResult) {
        el.comboCDetails.hidden = false;
        el.comboCDetails.innerHTML =
          '<div class="boundary-head"><strong>C · 密态计算证据</strong><span class="tag ' + (cResult.is_secure ? 'tag-success' : 'tag-amber') + '">' + (cResult.is_secure ? '真实 CKKS' : '明文模拟') + '</span></div>' +
          '<div class="boundary-list">' +
          boundaryItem(cResult.is_secure, cResult.is_secure ? '后端：' + cResult.backend : '未产生真实密文：' + cResult.backend) +
          boundaryItem(cResult.boundary_verified === true, cResult.boundary_verified === true ? '服务端无秘钥且尝试解密失败' : '本次边界自检未通过或未运行') +
          '<span class="boundary-item">' + icon('chart') + '<span>服务端密态内积 ' + formatMs(cResult.server_ms) + ' · 端到端 ' + formatMs(cResult.total_ms) + ' · 模板密文 ' + formatBytes(cResult.template_ciphertext_bytes) + '</span></span>' +
          '</div>';
      } else {
        el.comboCDetails.hidden = true;
        el.comboCDetails.innerHTML = '';
      }
    }
    var history = data.history || [];
    if (el.comboHistory) {
      el.comboHistory.innerHTML = history.length ? history.map(function (entry) {
        return '<div class="timeline-item"><span class="timeline-dot"></span><div class="timeline-body"><strong>' + (entry.version === null || entry.version === undefined ? '' : 'v' + esc(entry.version) + ' · ') + esc(entry.event) + '</strong><small>' + esc(data.user_id) + ' 的组合生命周期</small><span>' + esc(formatAuditTime(entry.created_at)) + '</span></div></div>';
      }).join('') : '<div class="table-empty">暂无组合身份记录。</div>';
    }
    var online = state.mode === 'online' && !state.combo.busy;
    if (el.comboRun) el.comboRun.disabled = !online || !active;
    if (el.comboRevoke) el.comboRevoke.disabled = !online || !active;
    if (el.comboReissue) el.comboReissue.disabled = !online || active || !data.archived;
    if (el.comboCard) el.comboCard.disabled = !online;
    if (el.comboManual) el.comboManual.disabled = !online;
  }

  async function loadCombinedStatus() {
    if (state.mode !== 'online' || !el.comboUser) return;
    var uid = el.comboUser.value;
    if (!uid) return;
    try {
      var data = await api('/api/combined/status?user_id=' + encodeURIComponent(uid));
      state.combo.status = data;
      if (!state.combo.latest) renderCombined(data);
    } catch (error) { handleApiError(error); }
  }

  async function runCombined(method) {
    if (state.mode !== 'online' || state.combo.busy) return;
    var uid = el.comboUser ? el.comboUser.value : '';
    if (!uid) { toast('请先选择操作身份。', 'error'); return; }
    var body = { user_id: uid, method: method };
    if (method === 'face') {
      var sid = el.comboSample ? el.comboSample.value : '';
      if (!sid) { toast('请选择组合核验样本。', 'error'); return; }
      body.sample_id = sid;
      body.consent = Boolean(el.comboConsent && el.comboConsent.checked);
      body.notice = Boolean(el.comboNotice && el.comboNotice.checked);
    } else {
      body.valid = true;
    }
    state.combo.busy = true;
    if (el.comboRun) setBusy(el.comboRun, true);
    ['comboUser', 'comboSample', 'comboRun', 'comboRevoke', 'comboReissue', 'comboCard', 'comboManual'].forEach(function (key) { if (el[key]) el[key].disabled = true; });
    try {
      var result = await api('/api/combined/verify', { method: 'POST', body: body });
      state.combo.latest = result;
      state.combo.status = result;
      renderCombined(result);
    } catch (error) {
      handleApiError(error);
    } finally {
      state.combo.busy = false;
      if (el.comboRun) setBusy(el.comboRun, false);
      renderCombined(state.combo.latest || state.combo.status);
    }
  }

  async function handleCombinedRevoke() {
    if (state.mode !== 'online' || state.combo.busy || !el.comboUser) return;
    var uid = el.comboUser.value;
    if (!uid) return;
    var ok = await askConfirm({
      title: '撤销组合身份？',
      message: '将销毁方案 A 的密钥，并联动阻断方案 B/C 对该身份的人脸核验；之后可重新签发恢复。',
      confirmLabel: '撤销并联动阻断'
    });
    if (!ok) return;
    state.combo.busy = true;
    try {
      var result = await api('/api/combined/revoke', { method: 'POST', body: { user_id: uid } });
      state.combo.status = result;
      state.combo.latest = null;
      renderCombined(result);
      toast('A 密钥已销毁，B/C 组合链路已联动阻断。', 'success');
    } catch (error) { handleApiError(error); }
    finally { state.combo.busy = false; renderCombined(state.combo.status); }
  }

  async function handleCombinedReissue() {
    if (state.mode !== 'online' || state.combo.busy || !el.comboUser) return;
    var uid = el.comboUser.value;
    if (!uid) return;
    state.combo.busy = true;
    try {
      var result = await api('/api/combined/reissue', { method: 'POST', body: { user_id: uid } });
      state.combo.status = result;
      state.combo.latest = null;
      renderCombined(result);
      toast('已重新签发新密钥版本，B/C 下次核验将使用新模板。', 'success');
    } catch (error) { handleApiError(error); }
    finally { state.combo.busy = false; renderCombined(state.combo.status); }
  }

  /* ----------------------------------------------------------- events and boot */
  async function refreshHealth() {
    if (state.mode !== 'online') { await connectLive(true); return; }
    setBusy(el.btnRefreshHealth, true);
    try {
      state.health = await api('/api/health');
      renderRuntime();
      renderCBackendBadge();
      renderOverviewCState();
      toast('本地服务状态已刷新。', 'success');
    } catch (error) {
      handleApiError(error);
    } finally {
      setBusy(el.btnRefreshHealth, false);
    }
  }

  function clearBDecision() {
    if (state.b.busy) return;
    state.b.latest = null;
    renderBEmpty(state.b.method);
  }

  function bindEvents() {
    if (el.navToggle) el.navToggle.addEventListener('click', function () {
      if (el.sidebar.classList.contains('is-open')) closeSidebar(); else openSidebar();
    });
    if (el.navBackdrop) el.navBackdrop.addEventListener('click', closeSidebar);
    if (el.navClose) el.navClose.addEventListener('click', closeSidebar);
    window.addEventListener('resize', function () { if (window.innerWidth > 980) closeSidebar(); });
    window.addEventListener('keydown', function (event) { if (event.key === 'Escape' && !el.confirmDialog.open) closeSidebar(); });

    document.addEventListener('click', function (event) {
      var link = event.target.closest ? event.target.closest('a[href^="#"]') : null;
      if (!link) return;
      var view = link.getAttribute('href').slice(1);
      if (!VIEW_TITLES[view]) return;
      event.preventDefault();
      goTo(view, true);
    });
    function syncFromHash() {
      var view = window.location.hash.replace('#', '');
      if (VIEW_TITLES[view] && view !== state.activeView) goTo(view, false);
    }
    window.addEventListener('hashchange', syncFromHash);
    window.addEventListener('popstate', syncFromHash);

    if (el.confirmOk) el.confirmOk.addEventListener('click', function () { settleConfirm(true); });
    if (el.confirmCancel) el.confirmCancel.addEventListener('click', function () { settleConfirm(false); });
    if (el.confirmX) el.confirmX.addEventListener('click', function () { settleConfirm(false); });
    if (el.confirmDialog) {
      el.confirmDialog.addEventListener('cancel', function (event) { event.preventDefault(); settleConfirm(false); });
      el.confirmDialog.addEventListener('click', function (event) { if (event.target === el.confirmDialog) settleConfirm(false); });
    }

    if (el.btnRefreshHealth) el.btnRefreshHealth.addEventListener('click', refreshHealth);
    if (el.btnExport) el.btnExport.addEventListener('click', handleExport);
    if (el.reportDownload) el.reportDownload.addEventListener('click', downloadReports);
    if (el.reportTabs) el.reportTabs.addEventListener('click', function (event) {
      var button = event.target.closest ? event.target.closest('button[data-report]') : null;
      if (button && !button.disabled) selectReport(button.getAttribute('data-report'));
    });

    if (el.baselineUser) el.baselineUser.addEventListener('change', function () {
      populateBaselineSamples();
      resetBaselineResult();
    });
    if (el.baselineSample) el.baselineSample.addEventListener('change', function () {
      updateBaselineSampleInfo();
      resetBaselineResult();
    });
    if (el.baselineRun) el.baselineRun.addEventListener('click', runBaseline);

    if (el.aUser) el.aUser.addEventListener('change', function () { populateASamples(false); });
    if (el.aSample) el.aSample.addEventListener('change', loadAStatus);
    if (el.aRevoke) el.aRevoke.addEventListener('click', handleRevoke);
    if (el.aReissue) el.aReissue.addEventListener('click', handleReissue);

    if (el.bUser) el.bUser.addEventListener('change', function () {
      populateBSamples();
      clearBDecision();
    });
    if (el.bSample) el.bSample.addEventListener('change', clearBDecision);
    if (el.bConsent) el.bConsent.addEventListener('change', clearBDecision);
    if (el.bNotice) el.bNotice.addEventListener('change', clearBDecision);
    if (el.bValid) el.bValid.addEventListener('change', clearBDecision);
    var methodButtons = document.querySelectorAll('.method-tab');
    for (var i = 0; i < methodButtons.length; i += 1) {
      methodButtons[i].addEventListener('click', function () { setBMethod(this.getAttribute('data-method')); });
    }
    if (el.bRun) el.bRun.addEventListener('click', runBVerify);
    if (el.bResult) el.bResult.addEventListener('click', handleReviewClick);

    if (el.cUser) el.cUser.addEventListener('change', function () { populateCSamples(); resetCResult(); });
    if (el.cSample) el.cSample.addEventListener('change', resetCResult);
    if (el.cRun) el.cRun.addEventListener('click', runCCompare);

    if (el.comboUser) el.comboUser.addEventListener('change', function () {
      populateComboSamples();
      state.combo.status = null;
      state.combo.latest = null;
      loadCombinedStatus();
    });
    if (el.comboSample) el.comboSample.addEventListener('change', clearCombinedDecision);
    if (el.comboConsent) el.comboConsent.addEventListener('change', clearCombinedDecision);
    if (el.comboNotice) el.comboNotice.addEventListener('change', clearCombinedDecision);
    if (el.comboRun) el.comboRun.addEventListener('click', function () { runCombined('face'); });
    if (el.comboRevoke) el.comboRevoke.addEventListener('click', handleCombinedRevoke);
    if (el.comboReissue) el.comboReissue.addEventListener('click', handleCombinedReissue);
    if (el.comboCard) el.comboCard.addEventListener('click', function () { runCombined('card'); });
    if (el.comboManual) el.comboManual.addEventListener('click', function () { runCombined('manual'); });
  }

  function init() {
    cacheElements();
    showLoadingSelects();
    setServiceStatus('booting');
    if (typeof window.FaceMesh === 'function' && el.faceCanvas) state.faceMesh = new window.FaceMesh(el.faceCanvas);
    setBMethod('face');
    bindEvents();
    if (window.FacePhotoApp && typeof window.FacePhotoApp.init === 'function') {
      window.FacePhotoApp.init({
        api: api,
        toast: toast,
        askConfirm: askConfirm,
        handleError: handleApiError,
        getOnline: function () { return state.mode === 'online'; }
      });
    }
    var initial = window.location.hash.replace('#', '');
    goTo(VIEW_TITLES[initial] ? initial : 'overview', false);
    if (window.location.protocol === 'file:') {
      applyOfflinePreview();
    } else {
      connectLive(false);
    }
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
