(() => {
  const elements = {
    backendState: document.querySelector("#backend-state"),
    clearButton: document.querySelector("#clear-button"),
    composer: document.querySelector("#composer"),
    emptyState: document.querySelector("#empty-state"),
    gpuValue: document.querySelector("#gpu-value"),
    generationGate: document.querySelector("#generation-gate"),
    generationGateDetail: document.querySelector("#generation-gate-detail"),
    generationGateTitle: document.querySelector("#generation-gate-title"),
    maxTokens: document.querySelector("#max-tokens"),
    memoryValue: document.querySelector("#memory-value"),
    messageCount: document.querySelector("#message-count"),
    messages: document.querySelector("#messages"),
    modelName: document.querySelector("#model-name"),
    newChatButton: document.querySelector("#new-chat-button"),
    prompt: document.querySelector("#prompt"),
    queueNotice: document.querySelector("#queue-notice"),
    runtimeState: document.querySelector("#runtime-state"),
    sendButton: document.querySelector("#send-button"),
    sessionList: document.querySelector("#session-list"),
    sessionState: document.querySelector("#session-state"),
    stateDetail: document.querySelector("#state-detail"),
    stateLabel: document.querySelector("#state-label"),
    temperature: document.querySelector("#temperature"),
    temperatureValue: document.querySelector("#temperature-value"),
  };

  const stateLabels = {
    active: "AI 可用",
    elastic_resident: "弹性推理",
    yielding: "生成已让渡",
    quiescing: "正在释放资源",
    hibernated: "模型已休眠",
    restoring: "正在恢复",
    error: "服务异常",
  };

  let sessions = loadSessions();
  let activeSessionId = loadActiveSessionId();
  if (!sessions.some((session) => session.id === activeSessionId)) {
    activeSessionId = sessions[0].id;
  }
  let messages = activeSession().messages;
  let controller = null;
  let generating = false;
  let generatingSessionId = "";
  let generationPaused = false;
  let runtimeState = "loading";
  let gateTimer = null;
  let pageUnloading = false;

  function makeSession(messages = []) {
    return {
      id: window.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(16).slice(2)}`,
      title: messages.find((item) => item.role === "user")?.content?.slice(0, 28) || "新对话",
      createdAt: Date.now(),
      updatedAt: Date.now(),
      activeReplayId: "",
      messages,
    };
  }

  function normalizeMessages(value) {
    return Array.isArray(value)
      ? value.filter((item) => item && ["user", "assistant"].includes(item.role))
      : [];
  }

  function loadSessions() {
    try {
      const stored = JSON.parse(localStorage.getItem("pllm-chat-sessions-v1") || "[]");
      if (Array.isArray(stored) && stored.length) {
        return stored.map((session) => ({
          ...makeSession(),
          ...session,
          messages: normalizeMessages(session.messages),
        }));
      }
    } catch (_) {
      // Fall through to the legacy single-conversation migration.
    }
    let legacy = [];
    try {
      legacy = normalizeMessages(JSON.parse(localStorage.getItem("pllm-chat-messages") || "[]"));
    } catch (_) {
      legacy = [];
    }
    return [makeSession(legacy)];
  }

  function loadActiveSessionId() {
    return localStorage.getItem("pllm-chat-active-session") || "";
  }

  function activeSession() {
    return sessions.find((session) => session.id === activeSessionId) || sessions[0];
  }

  function persistSessions() {
    const stable = sessions.map((session) => ({
      ...session,
      messages: session.messages.slice(-40),
    }));
    localStorage.setItem("pllm-chat-sessions-v1", JSON.stringify(stable));
    localStorage.setItem("pllm-chat-active-session", activeSessionId);
  }

  function saveMessages() {
    const session = activeSession();
    session.messages = messages.slice(-40);
    saveSession(session);
  }

  function saveSession(session) {
    if (!sessions.includes(session)) return;
    session.messages = session.messages.slice(-40);
    session.updatedAt = Date.now();
    session.title = session.messages.find((item) => item.role === "user")?.content?.slice(0, 28) || "新对话";
    if (session.id === activeSessionId) messages = session.messages;
    persistSessions();
    renderSessions();
  }

  function icon(name) {
    const node = document.createElement("i");
    node.setAttribute("data-lucide", name);
    return node;
  }

  function renderSessions() {
    elements.sessionList.replaceChildren();
    sessions.forEach((session) => {
      const row = document.createElement("div");
      row.className = `session-row${session.id === activeSessionId ? " active" : ""}`;
      const open = document.createElement("button");
      open.className = "session-open";
      open.type = "button";
      open.dataset.sessionId = session.id;
      open.title = session.title;
      open.textContent = session.title;
      const remove = document.createElement("button");
      remove.className = "session-delete";
      remove.type = "button";
      remove.dataset.deleteSessionId = session.id;
      remove.title = "永久删除";
      remove.append(icon("trash-2"));
      row.append(open, remove);
      elements.sessionList.append(row);
    });
    window.lucide?.createIcons();
  }

  function activateSession(sessionId) {
    if (sessionId === activeSessionId) return;
    const session = sessions.find((item) => item.id === sessionId);
    if (!session) return;
    activeSessionId = session.id;
    messages = session.messages;
    persistSessions();
    renderSessions();
    renderMessages();
    updateGenerationControls();
    resumePendingGeneration();
  }

  function createSession() {
    const session = makeSession();
    sessions.unshift(session);
    activeSessionId = session.id;
    messages = session.messages;
    persistSessions();
    renderSessions();
    renderMessages();
    updateGenerationControls();
    if (!generating) elements.prompt.focus();
  }

  function renderMessages() {
    elements.messages.querySelectorAll(".message").forEach((node) => node.remove());
    elements.emptyState.hidden = messages.length > 0;
    messages.forEach((message, index) => {
      const article = document.createElement("article");
      article.className = `message ${message.role}${message.pending ? " pending" : ""}${message.error ? " error" : ""}`;

      const avatar = document.createElement("div");
      avatar.className = "message-avatar";
      avatar.append(icon(message.role === "user" ? "user" : "sparkles"));

      const body = document.createElement("div");
      body.className = "message-body";
      const role = document.createElement("div");
      role.className = "message-role";
      role.textContent = message.role === "user" ? "你" : "Nemotron";
      const content = document.createElement("p");
      content.className = "message-content";
      content.textContent = message.content || (!message.pending && !message.reasoning ? "未返回内容" : "");
      body.append(role);
      if (message.reasoning) {
        const reasoning = document.createElement("div");
        reasoning.className = "message-reasoning";
        const reasoningLabel = document.createElement("span");
        reasoningLabel.textContent = "思考过程";
        const reasoningText = document.createElement("p");
        reasoningText.textContent = message.reasoning;
        reasoning.append(reasoningLabel, reasoningText);
        body.append(reasoning);
      }
      if (content.textContent) body.append(content);

      const copy = document.createElement("button");
      copy.className = "copy-message";
      copy.type = "button";
      copy.title = "复制消息";
      copy.dataset.index = String(index);
      copy.append(icon("copy"));
      article.append(avatar, body, copy);
      elements.messages.append(article);
    });
    elements.messageCount.textContent = String(messages.length);
    window.lucide?.createIcons();
    elements.messages.scrollTop = elements.messages.scrollHeight;
  }

  function updateGenerationControls() {
    const activeGenerating = generating && generatingSessionId === activeSessionId;
    const busyElsewhere = generating && !activeGenerating;
    elements.prompt.disabled = generating;
    elements.sessionState.textContent = activeGenerating
      ? "生成中"
      : busyElsewhere
        ? "其他对话生成中"
        : "等待";
    elements.sendButton.classList.toggle("generating", activeGenerating);
    elements.sendButton.disabled = busyElsewhere;
    elements.newChatButton.disabled = false;
    elements.sendButton.title = activeGenerating ? "停止生成" : busyElsewhere ? "另一对话正在生成" : "发送";
    elements.sendButton.replaceChildren(icon(activeGenerating ? "square" : "arrow-up"));
    if (!activeGenerating) hideGenerationGate();
    window.lucide?.createIcons();
    renderSessions();
  }

  function setGenerating(value, sessionId = "") {
    generating = value;
    generatingSessionId = value ? sessionId || activeSessionId : "";
    updateGenerationControls();
  }

  function showNotice(text) {
    elements.queueNotice.hidden = !text;
    elements.queueNotice.querySelector("span").textContent = text || "";
  }

  function showGenerationGate(state, title, detail) {
    window.clearTimeout(gateTimer);
    elements.generationGate.hidden = false;
    elements.generationGate.dataset.state = state;
    elements.generationGateTitle.textContent = title;
    elements.generationGateDetail.textContent = detail;
    const iconName = state === "paused" ? "pause" : state === "restoring" ? "refresh-cw" : "play";
    elements.generationGate.querySelector(".generation-gate-icon").replaceChildren(icon(iconName));
    window.lucide?.createIcons();
    if (state === "resumed") {
      gateTimer = window.setTimeout(() => {
        elements.generationGate.hidden = true;
      }, 2600);
    }
  }

  function hideGenerationGate() {
    window.clearTimeout(gateTimer);
    elements.generationGate.hidden = true;
  }

  async function updateStatus() {
    try {
      const response = await fetch("/api/v1/status", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const status = await response.json();
      const state = status.state || "error";
      runtimeState = state;
      const service = (status.services || [])[0] || {};
      const sensor = status.sensor || {};
      const activeGenerating = generating && generatingSessionId === activeSessionId;
      elements.runtimeState.dataset.state = state;
      elements.stateLabel.textContent = stateLabels[state] || state;
      elements.stateDetail.textContent = status.reason || "PLLM";
      elements.modelName.textContent = service.model || "未发现推理模型";
      elements.backendState.textContent = service.healthy ? "在线" : "离线";
      elements.gpuValue.textContent = sensor.gpu_util == null ? "--" : `${Number(sensor.gpu_util).toFixed(0)}%`;
      elements.memoryValue.textContent = sensor.gpu_memory_used_gb == null ? "--" : `${Number(sensor.gpu_memory_used_gb).toFixed(1)} GiB`;
      if (activeGenerating && ["yielding", "quiescing", "hibernated"].includes(state)) {
        generationPaused = true;
        showGenerationGate(
          "paused",
          state === "yielding" ? "生成已微暂停" : "模型已暂停",
          "原请求连接与完整 KV 状态已保留，前台 GPU 任务结束后将继续输出",
        );
        showNotice("");
      } else if (activeGenerating && state === "restoring") {
        generationPaused = true;
        showGenerationGate("restoring", "正在恢复生成", "正在校验 SSD 状态并恢复同一条 Nemotron 推理流");
        showNotice("");
      } else if (activeGenerating && generationPaused && ["active", "elastic_resident"].includes(state)) {
        showGenerationGate("resumed", "算力已恢复", "Nemotron 正在继续输出");
      } else if (["hibernated", "quiescing", "restoring"].includes(state)) {
        showNotice(state === "hibernated" ? "模型正在休眠，发送的消息会进入 PLLM 重放队列。" : "资源状态正在切换，请求可能短暂等待。 ");
      } else if (!activeGenerating) {
        showNotice("");
      }
    } catch (_) {
      elements.runtimeState.dataset.state = "error";
      elements.stateLabel.textContent = "控制器离线";
      elements.backendState.textContent = "离线";
    }
  }

  function processEvent(line, assistant, sessionId) {
    if (!line.startsWith("data:")) return false;
    const raw = line.slice(5).trim();
    if (!raw || raw === "[DONE]") return raw === "[DONE]";
    try {
      const event = JSON.parse(raw);
      if (event.error) {
        const streamError = new Error(event.error.message || "原始推理流发生错误");
        streamError.name = "PLLMStreamError";
        throw streamError;
      }
      const delta = event.choices?.[0]?.delta || {};
      const content = delta.content || "";
      const reasoning = delta.reasoning_content || delta.reasoning || "";
      if (content || reasoning) {
        assistant.content += content;
        assistant.reasoning += reasoning;
        if (sessionId === activeSessionId) renderMessages();
      }
    } catch (error) {
      if (error instanceof Error && eventError(error)) throw error;
      // Ignore malformed upstream events and continue reading the stream.
    }
    return false;
  }

  function eventError(error) {
    return error.name === "PLLMStreamError";
  }

  async function waitForActive(signal) {
    for (let attempt = 0; attempt < 240; attempt += 1) {
      if (signal.aborted) throw new DOMException("Aborted", "AbortError");
      const response = await fetch("/api/v1/status", { cache: "no-store", signal });
      if (response.ok) {
        const status = await response.json();
        runtimeState = status.state || "error";
        if (["active", "elastic_resident"].includes(runtimeState)) return;
      }
      await new Promise((resolve) => window.setTimeout(resolve, 500));
    }
    throw new Error("等待同一请求恢复超时");
  }

  async function consumeStream(initialResponse, assistant, streamId, sessionId) {
    let response = initialResponse;
    let receivedEvents = 0;
    let sawDone = false;
    let transportReconnects = 0;
    while (!sawDone) {
      try {
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        while (!sawDone) {
          const chunk = await reader.read();
          if (chunk.done) break;
          buffer += decoder.decode(chunk.value, { stream: true });
          const lines = buffer.split(/\r?\n/);
          buffer = lines.pop() || "";
          for (const line of lines) {
            if (line.startsWith("data:")) receivedEvents += 1;
            if (processEvent(line, assistant, sessionId)) {
              sawDone = true;
              break;
            }
          }
        }
        if (buffer) {
          if (buffer.startsWith("data:")) receivedEvents += 1;
          sawDone = processEvent(buffer, assistant, sessionId) || sawDone;
        }
        if (!sawDone) throw new Error("原始推理流传输连接提前结束");
      } catch (error) {
        if (
          error.name === "AbortError"
          || !streamId
          || transportReconnects >= 8
        ) throw error;
        transportReconnects += 1;
        showGenerationGate(
          "restoring",
          "同一请求仍在等待",
          "正在重新连接 PLLM 输出订阅；不会向模型发送第二个请求",
        );
        await waitForActive(controller.signal);
        response = await fetch(
          `/api/v1/streams/${encodeURIComponent(streamId)}?after=${receivedEvents}`,
          { cache: "no-store", signal: controller.signal },
        );
        if (!response.ok) throw new Error(`同一请求输出订阅恢复失败：HTTP ${response.status}`);
        showGenerationGate("resumed", "同一请求已恢复", "Nemotron 正在继续原始输出");
      }
    }
  }

  function replayIds(session) {
    return [...new Set([
      session.activeReplayId,
      ...session.messages.map((message) => message.replayId),
    ].filter(Boolean))];
  }

  function stopGeneration(session = activeSession()) {
    if (!generating || session.id !== generatingSessionId) return;
    const replayId = session.activeReplayId;
    controller?.abort();
    if (replayId) {
      fetch(`/api/v1/streams/${encodeURIComponent(replayId)}`, {
        method: "DELETE",
        keepalive: true,
      }).catch(() => {});
    }
  }

  async function purgeSession(session) {
    await Promise.all(replayIds(session).map((replayId) => (
      fetch(`/api/v1/replays/${encodeURIComponent(replayId)}`, {
        method: "DELETE",
      }).then((response) => {
        if (!response.ok) throw new Error(`永久删除失败：HTTP ${response.status}`);
      })
    )));
  }

  async function sendMessage() {
    const content = elements.prompt.value.trim();
    if (!content || generating) return;
    showNotice("");
    const userMessage = { role: "user", content };
    messages.push(userMessage);
    const assistant = { role: "assistant", content: "", reasoning: "", pending: true };
    messages.push(assistant);
    const session = activeSession();
    session.title = session.messages.find((item) => item.role === "user")?.content?.slice(0, 28) || "新对话";
    session.updatedAt = Date.now();
    persistSessions();
    renderSessions();
    elements.prompt.value = "";
    resizePrompt();
    renderMessages();
    setGenerating(true, session.id);
    generationPaused = false;
    hideGenerationGate();
    controller = new AbortController();

    try {
      const requestMessages = messages.filter((item) => !item.error).slice(0, -1).map(({ role, content: text }) => ({ role, content: text }));
      let response = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          model: elements.modelName.textContent || "nvidia/nemotron-3-super",
          messages: requestMessages,
          stream: true,
          temperature: Number(elements.temperature.value),
          max_tokens: Number(elements.maxTokens.value),
        }),
      });

      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        const replayId = response.headers.get("X-PLLM-Replay-ID");
        const detail = payload.error?.message || payload.error || `HTTP ${response.status}`;
        const requestError = new Error(replayId ? `${detail}\n重放 ID: ${replayId}` : detail);
        if (payload.error?.code === "inference_busy") {
          requestError.name = "PLLMBusyError";
        }
        throw requestError;
      }

      const streamId = response.headers.get("X-PLLM-Stream-ID");
      if (!streamId) throw new Error("PLLM 未返回可恢复的推理流 ID");
      session.activeReplayId = streamId;
      assistant.replayId = streamId;
      persistSessions();
      if (response.headers.get("X-PLLM-Stream-Reused") === "true") {
        showGenerationGate("resumed", "已连接原请求", "不会重复启动 Nemotron 推理");
      }
      await consumeStream(response, assistant, streamId, session.id);
    } catch (error) {
      if (pageUnloading) return;
      if (error.name === "AbortError") {
        assistant.content ||= "生成已停止";
      } else if (error.name === "PLLMBusyError") {
        const userIndex = messages.indexOf(userMessage);
        if (userIndex >= 0) messages.splice(userIndex, 2);
        elements.prompt.value = content;
        resizePrompt();
        showNotice("另一个对话仍在生成。请返回原对话继续查看，或先停止原请求。");
      } else {
        assistant.error = true;
        assistant.content = error.message;
        showNotice("请求未完成。模型休眠时可在控制中心恢复并重放该请求。");
      }
    } finally {
      if (pageUnloading) return;
      assistant.pending = false;
      if (session.activeReplayId === assistant.replayId) session.activeReplayId = "";
      controller = null;
      if (generatingSessionId === session.id) setGenerating(false);
      generationPaused = false;
      hideGenerationGate();
      saveSession(session);
      if (session.id === activeSessionId) renderMessages();
      updateStatus();
      elements.prompt.focus();
    }
  }

  async function resumePendingGeneration() {
    const session = activeSession();
    const replayId = session.activeReplayId;
    const assistant = [...messages].reverse().find(
      (message) => message.role === "assistant" && message.pending && message.replayId === replayId,
    );
    if (!replayId || !assistant || generating) return;
    setGenerating(true, session.id);
    generationPaused = false;
    controller = new AbortController();
    showGenerationGate("restoring", "正在重新连接", "正在恢复同一条 Nemotron 输出流");
    try {
      const response = await fetch(
        `/api/v1/streams/${encodeURIComponent(replayId)}?after=0`,
        { cache: "no-store", signal: controller.signal },
      );
      if (!response.ok) throw new Error(`原请求输出流不可用：HTTP ${response.status}`);
      assistant.content = "";
      assistant.reasoning = "";
      await consumeStream(response, assistant, replayId, session.id);
    } catch (error) {
      if (pageUnloading) return;
      if (error.name === "AbortError") {
        assistant.content ||= "生成已停止";
      } else {
        assistant.error = true;
        assistant.content = error.message;
      }
    } finally {
      if (pageUnloading) return;
      assistant.pending = false;
      if (session.activeReplayId === replayId) session.activeReplayId = "";
      controller = null;
      if (generatingSessionId === session.id) setGenerating(false);
      generationPaused = false;
      hideGenerationGate();
      saveSession(session);
      if (session.id === activeSessionId) renderMessages();
      updateStatus();
    }
  }

  function resizePrompt() {
    elements.prompt.style.height = "auto";
    elements.prompt.style.height = `${Math.min(180, elements.prompt.scrollHeight)}px`;
  }

  elements.composer.addEventListener("submit", (event) => {
    event.preventDefault();
    if (generating) stopGeneration(); else sendMessage();
  });
  elements.sendButton.addEventListener("click", (event) => {
    if (generating) {
      event.preventDefault();
      stopGeneration();
    }
  });
  elements.prompt.addEventListener("input", resizePrompt);
  elements.prompt.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  });
  elements.temperature.addEventListener("input", () => {
    elements.temperatureValue.textContent = Number(elements.temperature.value).toFixed(1);
  });
  elements.newChatButton.addEventListener("click", createSession);
  elements.sessionList.addEventListener("click", async (event) => {
    const remove = event.target.closest("[data-delete-session-id]");
    if (remove) {
      const sessionId = remove.dataset.deleteSessionId;
      const session = sessions.find((item) => item.id === sessionId);
      if (!session || !window.confirm(`永久删除“${session.title}”？`)) return;
      stopGeneration(session);
      try {
        await purgeSession(session);
      } catch (error) {
        showNotice(error.message || "永久删除失败，请稍后重试。");
        return;
      }
      sessions = sessions.filter((item) => item.id !== sessionId);
      if (!sessions.length) sessions = [makeSession()];
      if (activeSessionId === sessionId) activeSessionId = sessions[0].id;
      messages = activeSession().messages;
      persistSessions();
      renderSessions();
      renderMessages();
      updateGenerationControls();
      return;
    }
    const open = event.target.closest("[data-session-id]");
    if (open) activateSession(open.dataset.sessionId);
  });
  elements.clearButton.addEventListener("click", () => {
    if (messages.length && !window.confirm("清空当前对话？")) return;
    const session = activeSession();
    stopGeneration();
    purgeSession(session);
    session.activeReplayId = "";
    messages = [];
    saveMessages();
    showNotice("");
    renderMessages();
  });
  elements.messages.addEventListener("click", async (event) => {
    const button = event.target.closest(".copy-message");
    if (!button) return;
    const message = messages[Number(button.dataset.index)];
    if (message) {
      const text = [
        message.reasoning ? `思考过程\n${message.reasoning}` : "",
        message.content || "",
      ].filter(Boolean).join("\n\n");
      if (text) await navigator.clipboard.writeText(text);
    }
    button.replaceChildren(icon("check"));
    window.lucide?.createIcons();
    window.setTimeout(() => {
      button.replaceChildren(icon("copy"));
      window.lucide?.createIcons();
    }, 1200);
  });
  window.addEventListener("pagehide", () => {
    pageUnloading = true;
  });
  window.addEventListener("beforeunload", () => {
    pageUnloading = true;
  });

  renderSessions();
  renderMessages();
  resizePrompt();
  updateStatus();
  resumePendingGeneration();
  window.setInterval(updateStatus, 1500);
})();
