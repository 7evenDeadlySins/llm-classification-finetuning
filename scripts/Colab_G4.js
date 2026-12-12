await(async () => {
  const CONFIG = Object.freeze({
    MAX_ATTEMPTS: 999,       // 最大重试次数
    AUTO_RUN_ALL: true,      // 成功连上 G4 后自动触发“全部运行”
    TARGET_ACCELERATOR: 'GPU',
    TARGET_GPU: 'G4',
    POLL_MS: 150,
    RETRY_DELAY_MS: 350,
    CONNECT_SETTLE_MS: 5000, // 检测到回退后等待连接流程收敛的上限
    ALLOCATE_WAIT_MS: 15_000,
    RELEASE_RETRIES: 3,      // 后端 session 核验与残留清理最大轮次
    RPC_TIMEOUT_MS: 10_000,
    DIALOG_GRACE_MS: 250,    // 连接结束后的弹窗捕获宽限期
  });

  window.__stopG4Retry = false;
  const runId = (window.__g4RetryRunId = (window.__g4RetryRunId || 0) + 1);
  const shouldStop = () => Boolean(window.__stopG4Retry) || window.__g4RetryRunId !== runId;
  window.__stopG4 = () => { window.__stopG4Retry = true; };

  class FatalError extends Error { }

  const SKIP_TAGS = new Set(['STYLE', 'SCRIPT', 'NOSCRIPT', 'TEMPLATE']);
  const CONNECTING_STATES = new Set(['allocating', 'authorizing', 'connecting', 'initializing', 'restarting']);

  const RE = {
    blocker: /验证|captcha|robot|配额|quota|usage limit|上限|超过|cannot connect to .* backend/i,
    tooManySessions: /too many.*sessions|活动会话过多|会话过多|会话数.*上限/i,
    unavailable: /no backend|failed to assign|unavailable|cannot connect|unable to connect|could not connect|no accelerator|不可用|无法连接|无法分配|未能分配|连接失败|无加速器/i,
    disconnectDlg: /断开连接并删除运行时|重置此运行时|终止当前会话|disconnect and delete runtime|reset this runtime|terminate current session/i,
  };

  // ---------- 1. 基础工具 ----------

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  const withTimeout = async (promise, ms, label = 'operation') => {
    let timer = null;
    try {
      return await Promise.race([
        promise,
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(new Error(`${label} timeout (${ms}ms)`)), ms);
        }),
      ]);
    } finally {
      if (timer !== null) clearTimeout(timer);
    }
  };

  const extractFileId = (val) => {
    if (!val) return '';
    if (typeof val === 'string') return val.trim();
    if (typeof val === 'object') {
      if (typeof val.getFileId === 'function') return extractFileId(val.getFileId());
      return extractFileId(val.fileId || val.notebookId || val.id);
    }
    return '';
  };

  const normalizeTitle = (s) => (s || '').trim().replace(/\.ipynb$/i, '').trim();

  // ---------- 2. UI 弹窗 / 提示 / 阻断检测层 ----------

  class ColabUiBridge {
    deepText(root) {
      if (!root) return '';
      const out = [];
      const walk = (node) => {
        if (!node) return;
        if (node.nodeType === 3) {
          const text = node.textContent.trim();
          if (text) out.push(text);
          return;
        }
        if (
          node.nodeType === 1
          && (SKIP_TAGS.has(node.tagName) || (node.tagName === 'SLOT' && node.assignedNodes?.().length))
        ) {
          return;
        }
        if (node.shadowRoot) walk(node.shadowRoot);
        for (const child of node.childNodes) walk(child);
      };
      walk(root);
      return out.join(' ').replace(/\s+/g, ' ').trim();
    }

    isVisible(el) {
      if (!el?.isConnected) return false;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return false;
      for (let cur = el; cur?.nodeType === 1; cur = cur.parentElement || cur.getRootNode()?.host) {
        const cs = getComputedStyle(cur);
        if (cs.display === 'none' || cs.visibility === 'hidden' || Number(cs.opacity) <= 0) return false;
      }
      return true;
    }

    fallbackSnackbar() {
      return document.querySelector('colab-snackbar.gpu-model-fallback[open]');
    }

    dismissFallbackSnackbar() {
      const toast = this.fallbackSnackbar();
      if (!toast) return;
      try {
        toast.open = false;
        toast.close?.();
        toast.removeAttribute('open');
      } catch { }
    }

    openDialogs() {
      return [...document.querySelectorAll('md-dialog[open]')].filter(
        (dlg) => dlg.isConnected && !dlg.classList.contains('colab-dialog-closing'),
      );
    }

    classifyDialog(dlg) {
      if (!dlg) return 'other';
      if (dlg.classList.contains('blocked-dialog')) return 'blocker';
      if (dlg.id === 'error-dialog') return 'error';
      if (dlg.id === 'sessions-dialog') return 'sessions';
      if (dlg.classList.contains('change-runtime-type')) return 'change_runtime';
      const text = this.deepText(dlg);
      if (RE.tooManySessions.test(text)) return 'too_many_sessions';
      if (RE.disconnectDlg.test(text)) return 'disconnect';
      if (RE.blocker.test(text)) return 'blocker';
      if (RE.unavailable.test(text)) return 'unavailable';
      return 'other';
    }

    detectBlocker() {
      const challengeFrames = document.querySelectorAll(
        'iframe[src*="recaptcha/api2/bframe"], iframe[src*="recaptcha/enterprise/bframe"], iframe[title*="challenge" i], iframe[name^="c-"]',
      );
      if ([...challengeFrames].some((frame) => this.isVisible(frame))) {
        return '检测到可见的 reCAPTCHA 人机验证';
      }
      for (const dlg of this.openDialogs()) {
        if (this.classifyDialog(dlg) === 'blocker') {
          return `检测到阻断弹窗: ${this.deepText(dlg).slice(0, 100)}`;
        }
      }
      return null;
    }

    async closeDialog(dlg, returnValue = 'cancel') {
      if (!dlg?.isConnected || !dlg.hasAttribute('open')) return true;
      try {
        if (dlg.updateComplete) {
          await withTimeout(dlg.updateComplete, 600, 'dialog.updateComplete').catch(() => { });
        }
      } catch { }
      if (!dlg.isConnected || !dlg.hasAttribute('open')) return true;

      try {
        dlg.close?.(returnValue);
      } catch { }

      const end = Date.now() + 1000;
      while (Date.now() < end && !shouldStop()) {
        if (!dlg.isConnected || !dlg.hasAttribute('open') || dlg.open === false) return true;
        await sleep(50);
      }

      const fallbackBtn = dlg.querySelector(
        `[dialogaction="${returnValue}"], [value="${returnValue}"], md-filled-button, md-text-button, button`,
      );
      fallbackBtn?.click?.();
      await sleep(120);
      if (dlg.isConnected && dlg.hasAttribute('open')) {
        dlg.removeAttribute('open');
      }
      return !dlg.isConnected || !dlg.hasAttribute('open');
    }

    async clearTransientDialogs() {
      if (shouldStop() || this.detectBlocker()) return;
      for (const dlg of this.openDialogs()) {
        const kind = this.classifyDialog(dlg);
        if (kind === 'error') {
          await this.closeDialog(dlg, 'ok');
        } else if (kind === 'disconnect' || kind === 'change_runtime' || kind === 'sessions' || kind === 'unavailable') {
          await this.closeDialog(dlg, 'cancel');
        }
      }
    }

    playSuccessSound() {
      try {
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (!Ctx) return;
        const ctx = new Ctx();
        ctx.resume?.().catch(() => { });
        [523.25, 659.25, 783.99].forEach((freq, idx) => {
          const osc = ctx.createOscillator();
          const gain = ctx.createGain();
          const t = ctx.currentTime + idx * 0.12;
          osc.type = 'sine';
          osc.frequency.setValueAtTime(freq, t);
          gain.gain.setValueAtTime(0.2, t);
          gain.gain.exponentialRampToValueAtTime(0.001, t + 0.25);
          osc.connect(gain);
          gain.connect(ctx.destination);
          osc.start(t);
          osc.stop(t + 0.25);
        });
        setTimeout(() => ctx.close?.(), 800);
      } catch { }
    }
  }

  // ---------- 3. Colab 内部运行时适配层 ----------

  class ColabRuntimeAdapter {
    constructor() {
      const globalColab = window.colab?.global;
      const notebook = globalColab?.notebook
        || document.querySelector('colab-connect-button')?.notebook
        || document.querySelector('colab-status-bar')?.notebook
        || null;
      const notebookModel = globalColab?.notebookModel || notebook?.getNotebookModel?.() || null;
      const kernel = notebook?.getKernel?.() || notebook?.kernel || null;

      if (!notebook || !notebookModel || !kernel) {
        throw new FatalError('未找到 Colab 运行时对象 (colab.global.notebook / kernel)，请确认笔记本已完全加载');
      }

      this.notebook = notebook;
      this.notebookModel = notebookModel;
      this.kernel = kernel;
      this.activeConnect = null;
    }

    getFileId() {
      return (
        extractFileId(this.notebookModel.getFileId?.())
        || extractFileId(this.kernel.getNotebookId?.())
        || extractFileId(this.kernel.notebookId)
        || location.pathname.match(/\/drive\/([A-Za-z0-9_-]+)/)?.[1]
        || ''
      );
    }

    getNotebookId() {
      return this.kernel.getNotebookId?.() || null;
    }

    getTitle() {
      return (
        this.notebookModel.getTitle?.()
        || document.querySelector('#doc-name')?.value
        || document.title.replace(/\s*-\s*Colab\s*$/i, '')
      ).trim();
    }

    getState() {
      return String(this.kernel.getState?.() || 'connect');
    }

    isDisconnected() {
      return this.getState() === 'connect';
    }

    isConnecting() {
      return CONNECTING_STATES.has(this.getState());
    }

    isConnected() {
      return Boolean(this.kernel.isConnected?.());
    }

    isRunning() {
      return Boolean(this.kernel.isRunning?.());
    }

    getManagedEndpoint() {
      return this.kernel.getEndpoint?.()?.getManagedEndpoint?.() || null;
    }

    getAssignedBackend() {
      const ep = this.getManagedEndpoint();
      const source = ep || (!this.isDisconnected() ? this.kernel.runtime : null);
      if (!source) return null;
      const accelerator = String(source.getAccelerator?.() || '').toUpperCase();
      const model = String(source.getAcceleratorModel?.() || '').toUpperCase();
      const shape = String(source.getMachineShape?.() || '');
      return {
        managedId: ep?.managedId || '',
        accelerator,
        model,
        shape,
        kind: this.kernel.runtime?.kind || (ep ? 'gce' : ''),
        label: [accelerator || 'CPU', model].filter(Boolean).join(' / '),
      };
    }

    isG4Backend(info) {
      return Boolean(
        info
        && info.accelerator === CONFIG.TARGET_ACCELERATOR
        && info.model === CONFIG.TARGET_GPU,
      );
    }

    verifyG4Eligibility() {
      const ccu = this.notebook.appModel?.paidResourceMonitor?.lastFetched?.();
      const eligible = ccu?.eligibleGpus;
      if (Array.isArray(eligible) && eligible.length > 0 && !eligible.map((g) => String(g).toUpperCase()).includes(CONFIG.TARGET_GPU)) {
        throw new FatalError(`当前账号可用 GPU 列表 (${eligible.join(', ')}) 不包含 ${CONFIG.TARGET_GPU}`);
      }
    }

    ensureG4Selected() {
      if (this.isRunning()) {
        throw new Error('不能在内核运行中直接修改 notebookModel 运行时配置');
      }
      const curAcc = String(this.notebookModel.getAccelerator?.() || '').toUpperCase();
      const curModel = String(this.notebookModel.getAcceleratorModel?.() || '').toUpperCase();
      if (curAcc !== CONFIG.TARGET_ACCELERATOR || curModel !== CONFIG.TARGET_GPU) {
        this.notebookModel.setRuntime({
          accelerator: CONFIG.TARGET_ACCELERATOR,
          acceleratorModel: CONFIG.TARGET_GPU,
        });
      }
    }

    subscribeState(listener) {
      const keys = [];
      if (typeof this.kernel.listen === 'function' && typeof this.kernel.unlistenByKey === 'function') {
        for (const evt of ['state_changed', 'disconnected', 'unassigned']) {
          try {
            keys.push(this.kernel.listen(evt, listener));
          } catch { }
        }
      }
      return () => {
        for (const key of keys) {
          try {
            this.kernel.unlistenByKey(key);
          } catch { }
        }
      };
    }

    startManagedConnect() {
      if (this.activeConnect && !this.activeConnect.settled) {
        return this.activeConnect;
      }
      const entry = { settled: false, error: null, promise: null };
      entry.promise = Promise.resolve()
        .then(() => this.notebook.requestManagedGceVmConnect())
        .catch((err) => {
          entry.error = err;
        })
        .finally(() => {
          entry.settled = true;
        });
      this.activeConnect = entry;
      return entry;
    }

    async waitActiveConnectSettled(timeoutMs = 5000) {
      const entry = this.activeConnect;
      if (!entry || entry.settled) return true;
      const end = Date.now() + timeoutMs;
      while (Date.now() < end && !entry.settled && !shouldStop()) {
        await Promise.race([entry.promise, sleep(80)]);
      }
      return entry.settled;
    }

    async runAll() {
      const end = Date.now() + 3000;
      while (Date.now() < end && !shouldStop() && this.isConnected() && this.getState() !== 'kernel idle') {
        await sleep(80);
      }
      if (shouldStop() || !this.isConnected()) return false;
      if (typeof this.notebook.runAll === 'function') {
        this.notebook.runAll();
        return true;
      }
      const btn = document.querySelector('#toolbar-run-button');
      if (btn) {
        btn.click();
        return true;
      }
      return false;
    }
  }

  // ---------- 4. Session 释放与后端核验层 ----------

  class SessionReleaser {
    constructor(adapter, ui) {
      this.adapter = adapter;
      this.ui = ui;
      // 仅记录本标签页实际挂载过的 managedId，用于精准清理“Unknown notebook”残留 VM，绝不误伤其他笔记本
      this.ownedManagedIds = new Set();
    }

    trackCurrentEndpoint() {
      const managedId = this.adapter.getManagedEndpoint()?.managedId;
      if (managedId) this.ownedManagedIds.add(managedId);
      return managedId || '';
    }

    getSessionManagedId(session) {
      return session?.tunnelEndpoint?.getManagedEndpoint?.()?.managedId || session?.tunnelEndpoint?.managedId || '';
    }

    isOwnedSession(session, allSessions) {
      if (!session) return false;

      const sManagedId = this.getSessionManagedId(session);
      if (sManagedId && this.ownedManagedIds.has(sManagedId)) return true;

      const curKernelId = this.adapter.kernel.getKernelId?.();
      if (curKernelId && session.kernelId && session.kernelId === curKernelId) return true;

      const curSessionId = this.adapter.kernel.runtime?.sessionId;
      if (curSessionId && session.sessionId && session.sessionId === curSessionId) return true;

      const myNbId = this.adapter.getNotebookId();
      if (myNbId && typeof session.notebookId?.equals === 'function' && session.notebookId.equals(myNbId)) {
        return true;
      }

      const myFileId = this.adapter.getFileId();
      const sFileId = extractFileId(session.fileId) || extractFileId(session.notebookId);
      if (sFileId) {
        return Boolean(myFileId && sFileId === myFileId);
      }

      // 无 fileId 且非第三方/未知会话时，仅允许唯一标题精确匹配
      if (session.thirdPartySession) return false;
      const title = (session.title || '').trim();
      const myTitle = this.adapter.getTitle();
      if (!title || title === 'Unknown notebook' || !myTitle) return false;

      const normTarget = normalizeTitle(myTitle);
      const candidates = allSessions.filter((item) => {
        if (item.thirdPartySession) return false;
        if (extractFileId(item.fileId) || extractFileId(item.notebookId)) return false;
        const t = (item.title || '').trim();
        return t === myTitle || (normTarget && normalizeTitle(t) === normTarget);
      });
      return candidates.length === 1 && candidates[0] === session;
    }

    async listOwnedSessions() {
      const allSessions = await withTimeout(
        this.adapter.kernel.listNotebookSessions(),
        CONFIG.RPC_TIMEOUT_MS,
        'listNotebookSessions',
      );
      const liveIds = new Set(allSessions.map((s) => this.getSessionManagedId(s)).filter(Boolean));
      const activeManagedId = this.adapter.getManagedEndpoint()?.managedId || '';
      for (const id of [...this.ownedManagedIds]) {
        if (!liveIds.has(id) && id !== activeManagedId) {
          this.ownedManagedIds.delete(id);
        }
      }
      const ownedSessions = allSessions.filter((s) => this.isOwnedSession(s, allSessions));
      return { allSessions, ownedSessions };
    }

    async terminateSessionSafe(session) {
      const sManagedId = this.getSessionManagedId(session);
      const curManagedId = this.adapter.getManagedEndpoint()?.managedId || '';
      const curKernelId = this.adapter.kernel.getKernelId?.() || '';
      const curSessionId = this.adapter.kernel.runtime?.sessionId || '';

      // 先断开本地内核再 DeleteAssignment，避免 terminateSession 后前端对旧 VM 幽灵重连
      if (
        (sManagedId && sManagedId === curManagedId)
        || (curKernelId && session.kernelId === curKernelId)
        || (curSessionId && session.sessionId === curSessionId)
      ) {
        this.adapter.kernel.disconnect(true);
      }

      try {
        await withTimeout(
          this.adapter.kernel.terminateSession(session),
          CONFIG.RPC_TIMEOUT_MS,
          'terminateSession',
        );
      } catch (err) {
        const status = err?.response?.status ?? err?.status;
        if (status === 404 || status === 502) return;
        throw err;
      }
    }

    async settleBeforeRelease(waitConnectMs) {
      this.trackCurrentEndpoint();
      const activeEntry = this.adapter.activeConnect;
      const inFlight = this.adapter.isConnecting() || Boolean(activeEntry && !activeEntry.settled);
      if (!inFlight) return { becameG4: false };

      const hasEndpoint = Boolean(this.adapter.getManagedEndpoint());
      const deadline = Date.now() + (hasEndpoint ? waitConnectMs : CONFIG.ALLOCATE_WAIT_MS);

      while (Date.now() < deadline && !shouldStop() && !this.ui.detectBlocker()) {
        this.trackCurrentEndpoint();
        for (const dlg of this.ui.openDialogs()) {
          const kind = this.ui.classifyDialog(dlg);
          if (kind === 'unavailable') await this.ui.closeDialog(dlg, 'cancel');
          else if (kind === 'error') await this.ui.closeDialog(dlg, 'ok');
        }

        const connectDone = !activeEntry || activeEntry.settled;
        if ((connectDone && !this.adapter.isConnecting()) || this.adapter.isConnected() || (connectDone && this.adapter.isDisconnected())) {
          break;
        }
        await sleep(100);
      }

      this.trackCurrentEndpoint();
      const info = this.adapter.getAssignedBackend();
      if (this.adapter.isConnected() && this.adapter.isG4Backend(info) && !this.ui.fallbackSnackbar()) {
        return { becameG4: true, label: info.label };
      }
      return { becameG4: false };
    }

    async waitLocalDisconnected(timeoutMs = 2000) {
      const end = Date.now() + timeoutMs;
      while (Date.now() < end && !shouldStop()) {
        if (this.adapter.isDisconnected() && !this.adapter.getManagedEndpoint()) return true;
        await sleep(80);
      }
      return this.adapter.isDisconnected() && !this.adapter.getManagedEndpoint();
    }

    async releaseCurrentSession({ waitConnectMs = CONFIG.CONNECT_SETTLE_MS } = {}) {
      this.ui.dismissFallbackSnackbar();

      const settleRes = await this.settleBeforeRelease(waitConnectMs);
      if (settleRes.becameG4) {
        return { released: false, becameG4: true, label: settleRes.label, terminatedCount: 0 };
      }
      if (shouldStop() || this.ui.detectBlocker()) {
        return { released: false, becameG4: false, terminatedCount: 0 };
      }

      let terminatedCount = 0;

      // 阶段 1：优先使用 unassignCurrentVm({ skipConfirm: true })
      // 同步 disconnect() 并直接 DeleteAssignment，跳过弹窗与 IPython session 404 等待
      const ep = this.adapter.getManagedEndpoint();
      if (ep) {
        this.trackCurrentEndpoint();
        try {
          await withTimeout(
            this.adapter.kernel.unassignCurrentVm({ skipConfirm: true }),
            CONFIG.RPC_TIMEOUT_MS,
            'unassignCurrentVm',
          );
          terminatedCount++;
        } catch (err) {
          console.warn('[G4] unassignCurrentVm 异常，将由后端 session 核验兜底:', err?.message || err);
        }
      } else if (this.adapter.isConnected() || this.adapter.isRunning()) {
        this.adapter.kernel.disconnect(true);
      }

      // 阶段 2：等待可能被打断的连接 Promise 收敛，并清理瞬态弹窗
      await this.adapter.waitActiveConnectSettled(3000);
      await this.ui.clearTransientDialogs();

      // 阶段 3：强制通过 listNotebookSessions() 核验后端，清理 b/396130284 及失败残留
      let backendClear = false;
      for (let round = 0; round < CONFIG.RELEASE_RETRIES && !shouldStop() && !this.ui.detectBlocker(); round++) {
        let ownedSessions = [];
        try {
          ({ ownedSessions } = await this.listOwnedSessions());
        } catch (err) {
          console.warn(`[G4] 第 ${round + 1} 次核验后端 session 失败:`, err?.message || err);
          await sleep(400 * (round + 1));
          continue;
        }

        if (ownedSessions.length === 0) {
          backendClear = true;
          break;
        }

        for (const sess of ownedSessions) {
          if (shouldStop() || this.ui.detectBlocker()) break;
          const sid = this.getSessionManagedId(sess) || sess.sessionId || 'unknown';
          const gpu = sess.tunnelEndpoint?.getAcceleratorModel?.() || sess.tunnelEndpoint?.getAccelerator?.() || 'CPU';
          console.log(`[G4] 清理当前笔记本残留 session (${gpu}, ${sid})...`);
          try {
            await this.terminateSessionSafe(sess);
            terminatedCount++;
          } catch (err) {
            console.warn(`[G4] terminateSession 失败 (${sid}):`, err?.message || err);
          }
        }
        await sleep(300 * (round + 1));
      }

      if (!this.adapter.isDisconnected() || this.adapter.getManagedEndpoint()) {
        this.adapter.kernel.disconnect(true);
      }
      const localClear = await this.waitLocalDisconnected(2000);
      await this.ui.clearTransientDialogs();
      this.ui.dismissFallbackSnackbar();

      return {
        released: Boolean(backendClear && localClear),
        becameG4: false,
        terminatedCount,
      };
    }

    async sweepOrphanSessions() {
      if (shouldStop() || this.ui.detectBlocker()) return 0;
      try {
        const { ownedSessions } = await this.listOwnedSessions();
        if (!ownedSessions.length) return 0;
        console.log(`[G4] 发现当前笔记本存在 ${ownedSessions.length} 个未释放后端 session，先执行清理...`);
        const res = await this.releaseCurrentSession({ waitConnectMs: 0 });
        return res.terminatedCount;
      } catch (err) {
        console.warn('[G4] 预检残留 session 失败（忽略继续）:', err?.message || err);
        return 0;
      }
    }
  }

  // ---------- 5. 主状态机编排 ----------

  class G4Connector {
    constructor(adapter, ui, releaser) {
      this.adapter = adapter;
      this.ui = ui;
      this.releaser = releaser;
    }

    async handleSuccess(label) {
      console.log(`[G4] 成功连接 ${label}`);
      this.ui.playSuccessSound();
      if (CONFIG.AUTO_RUN_ALL) {
        const triggered = await this.adapter.runAll();
        if (!triggered) {
          console.warn('[G4] 未能自动触发“全部运行”');
        }
      }
    }

    async inspectDialogs() {
      for (const dlg of this.ui.openDialogs()) {
        const kind = this.ui.classifyDialog(dlg);
        if (kind === 'blocker') {
          return { kind: 'blocker', reason: `检测到阻断弹窗: ${this.ui.deepText(dlg).slice(0, 100)}` };
        }
        if (kind === 'too_many_sessions') {
          await this.ui.closeDialog(dlg, 'cancel');
          return { kind: 'too_many_sessions' };
        }
        if (kind === 'unavailable') {
          const text = this.ui.deepText(dlg).slice(0, 120);
          await this.ui.closeDialog(dlg, 'cancel');
          return { kind: 'unavailable', text };
        }
        if (kind === 'error') {
          await this.ui.closeDialog(dlg, 'ok');
        } else if (kind === 'disconnect') {
          await this.ui.closeDialog(dlg, 'cancel');
        }
      }
      return null;
    }

    async waitConnectOutcome() {
      let wakeResolve = null;
      const wake = () => {
        if (wakeResolve) {
          const fn = wakeResolve;
          wakeResolve = null;
          fn();
        }
      };
      const waitTick = () => new Promise((resolve) => {
        let timer = null;
        const finish = () => {
          if (timer !== null) {
            clearTimeout(timer);
            timer = null;
          }
          if (wakeResolve === finish) wakeResolve = null;
          resolve();
        };
        wakeResolve = finish;
        timer = setTimeout(finish, CONFIG.POLL_MS);
      });

      const dispose = this.adapter.subscribeState(wake);
      try {
        while (true) {
          if (shouldStop()) return { kind: 'stopped' };

          const blocker = this.ui.detectBlocker();
          if (blocker) return { kind: 'blocker', reason: blocker };

          const dlgOutcome = await this.inspectDialogs();
          if (dlgOutcome) return dlgOutcome;

          this.releaser.trackCurrentEndpoint();
          const info = this.adapter.getAssignedBackend();

          if (info && !this.adapter.isG4Backend(info)) {
            return { kind: 'fallback', label: info.label };
          }
          const fb = this.ui.fallbackSnackbar();
          if (fb) {
            return { kind: 'fallback', label: info?.label || this.ui.deepText(fb) || '非 G4' };
          }

          if (this.adapter.isConnected()) {
            if (this.adapter.isG4Backend(info) && !this.ui.fallbackSnackbar()) {
              return { kind: 'g4', label: info.label };
            }
            if (info) {
              return { kind: 'fallback', label: info.label };
            }
          }

          const activeEntry = this.adapter.activeConnect;
          if (this.adapter.isDisconnected() && (!activeEntry || activeEntry.settled)) {
            // Q3c 异常后弹窗为异步挂载，等待极短宽限期以捕获 blocked / too_many_sessions / unavailable
            const graceEnd = Date.now() + CONFIG.DIALOG_GRACE_MS;
            while (Date.now() < graceEnd && !shouldStop()) {
              const lateBlocker = this.ui.detectBlocker();
              if (lateBlocker) return { kind: 'blocker', reason: lateBlocker };
              const lateDlg = await this.inspectDialogs();
              if (lateDlg) return lateDlg;
              await sleep(50);
            }
            return { kind: 'disconnected', error: activeEntry?.error || null };
          }

          await waitTick();
        }
      } finally {
        dispose();
      }
    }

    async handleOutcome(outcome) {
      switch (outcome.kind) {
        case 'stopped':
          console.log('[G4] 已手动停止');
          return true;

        case 'blocker':
          console.warn('[G4] 触发人工阻断，停止重试:', outcome.reason);
          return true;

        case 'g4':
          await this.handleSuccess(outcome.label);
          return true;

        case 'fallback': {
          console.log(`[G4] 检测到回退 (${outcome.label})，释放当前笔记本 session...`);
          const res = await this.releaser.releaseCurrentSession();
          if (res.becameG4) {
            await this.handleSuccess(res.label);
            return true;
          }
          if (!res.released && !shouldStop() && !this.ui.detectBlocker()) {
            console.warn('[G4] 本次释放未完全确认，将在下一轮重试前再次核验');
          }
          return false;
        }

        case 'too_many_sessions': {
          console.warn('[G4] 检测到“活动会话过多”，尝试清理当前笔记本残留 session...');
          await this.adapter.waitActiveConnectSettled(2000);
          const res = await this.releaser.releaseCurrentSession({ waitConnectMs: 0 });
          if (res.terminatedCount === 0) {
            let summary = '';
            try {
              const { allSessions } = await this.releaser.listOwnedSessions();
              summary = allSessions.map((s) => `${s.title || 'Unknown'} (${s.tunnelEndpoint?.getAcceleratorModel?.() || 'CPU'})`).join(', ');
            } catch { }
            throw new FatalError(
              `并发会话数已达上限，且当前笔记本无可释放会话（其他会话未自动终止${summary ? `: ${summary}` : ''}）`,
            );
          }
          return false;
        }

        case 'unavailable':
          console.log('[G4] G4 暂不可用，已关闭提示并准备重试');
          await this.adapter.waitActiveConnectSettled(2000);
          if (this.releaser.ownedManagedIds.size > 0) {
            await this.releaser.sweepOrphanSessions();
          }
          await sleep(CONFIG.RETRY_DELAY_MS);
          return false;

        case 'disconnected':
          console.warn('[G4] 连接中断并回到未连接状态，准备重试...', outcome.error?.message || '');
          await this.adapter.waitActiveConnectSettled(2000);
          if (this.releaser.ownedManagedIds.size > 0) {
            await this.releaser.sweepOrphanSessions();
          }
          await sleep(CONFIG.RETRY_DELAY_MS);
          return false;

        default:
          return false;
      }
    }

    async recover() {
      await this.adapter.waitActiveConnectSettled(2000);
      await this.ui.clearTransientDialogs();
      this.ui.dismissFallbackSnackbar();
      await sleep(CONFIG.RETRY_DELAY_MS);
    }

    async run() {
      console.log(
        `[G4] 启动自动连接 (${this.adapter.getTitle() || '未命名笔记本'}, fileId=${this.adapter.getFileId() || 'N/A'})；随时执行 window.__stopG4() 可停止`,
      );
      this.adapter.verifyG4Eligibility();

      let finished = false;
      for (let attempt = 1; attempt <= CONFIG.MAX_ATTEMPTS && !shouldStop(); attempt++) {
        const blocker = this.ui.detectBlocker();
        if (blocker) {
          console.warn('[G4] 触发人工阻断，停止重试:', blocker);
          finished = true;
          break;
        }

        try {
          await this.ui.clearTransientDialogs();
          this.ui.dismissFallbackSnackbar();
          this.releaser.trackCurrentEndpoint();

          if (this.adapter.isConnected()) {
            const info = this.adapter.getAssignedBackend();
            if (this.adapter.isG4Backend(info) && !this.ui.fallbackSnackbar()) {
              await this.handleSuccess(info.label);
              finished = true;
              break;
            }
            console.log(`[G4] 第 ${attempt}/${CONFIG.MAX_ATTEMPTS} 轮：当前为非 G4 (${info?.label || '未知'})，先释放当前 session...`);
            const rel = await this.releaser.releaseCurrentSession({ waitConnectMs: 0 });
            if (rel.becameG4) {
              await this.handleSuccess(rel.label);
              finished = true;
              break;
            }
            if (!rel.released) {
              await sleep(CONFIG.RETRY_DELAY_MS);
              continue;
            }
          } else if (this.adapter.isConnecting()) {
            console.log(`[G4] 第 ${attempt}/${CONFIG.MAX_ATTEMPTS} 轮：检测到正在连接/分配，继续等待...`);
            const outcome = await this.waitConnectOutcome();
            if (await this.handleOutcome(outcome)) {
              finished = true;
              break;
            }
            continue;
          } else if (attempt === 1 || this.releaser.ownedManagedIds.size > 0) {
            await this.releaser.sweepOrphanSessions();
            if (shouldStop()) break;
          }

          if (!this.adapter.isDisconnected()) {
            await sleep(CONFIG.RETRY_DELAY_MS);
            continue;
          }

          this.adapter.ensureG4Selected();
          console.log(`[G4] 第 ${attempt}/${CONFIG.MAX_ATTEMPTS} 次尝试连接 ${CONFIG.TARGET_GPU}...`);
          this.adapter.startManagedConnect();

          const outcome = await this.waitConnectOutcome();
          if (await this.handleOutcome(outcome)) {
            finished = true;
            break;
          }
        } catch (err) {
          if (err instanceof FatalError) {
            console.error('[G4] 终止:', err.message);
            finished = true;
            break;
          }
          console.warn('[G4] 本轮异常，恢复后重试:', err?.message || err);
          await this.recover();
        }
      }

      if (!finished && !shouldStop()) {
        console.warn(`[G4] 已达到最大重试次数 (${CONFIG.MAX_ATTEMPTS})，停止重试`);
      }
    }
  }

  const ui = new ColabUiBridge();
  const adapter = new ColabRuntimeAdapter();
  const releaser = new SessionReleaser(adapter, ui);
  const connector = new G4Connector(adapter, ui, releaser);
  await connector.run();
})();