const app = document.getElementById("app");
const startBtn = document.getElementById("startBtn");
const liveBadge = document.getElementById("liveBadge");
const statusText = document.getElementById("statusText");
const detectedName = document.getElementById("detectedName");
const yamnetLabel = document.getElementById("yamnetLabel");
const confidence = document.getElementById("confidence");
const dangerScore = document.getElementById("dangerScore");
const dangerText = document.getElementById("dangerText");
const actionText = document.getElementById("actionText");
const repeatText = document.getElementById("repeatText");
const connectionText = document.getElementById("connectionText");
const errorBox = document.getElementById("errorBox");
const top5 = document.getElementById("top5");
const sensitivitySelect = document.getElementById("sensitivity");

let running = false;
let ws = null;
let stream = null;
let audioContext = null;
let source = null;
let processor = null;
let chunks = [];
let pendingSamples = 0;
let lastVibrationAt = 0;

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.textContent = "";
  errorBox.classList.add("hidden");
}

function setTheme(color) {
  app.classList.remove(
    "theme-green",
    "theme-yellow",
    "theme-orange",
    "theme-red"
  );
  app.classList.add(`theme-${color || "green"}`);
}

function levelLabel(level) {
  return ["", "안전", "관심", "주의", "위험"][level || 1];
}

function renderTop5(items) {
  if (!items || items.length === 0) {
    top5.innerHTML = '<div class="empty">뚜렷한 소리가 없습니다.</div>';
    return;
  }

  top5.innerHTML = items.map((item, index) => `
    <div class="top-row">
      <span class="rank">${index + 1}</span>
      <div class="top-main">
        <div class="top-label">
          <span>${escapeHtml(item.label)}</span>
          <strong>${Number(item.confidence).toFixed(1)}%</strong>
        </div>
        <div class="bar">
          <div class="bar-fill" style="width:${Math.min(Number(item.confidence), 100)}%"></div>
        </div>
      </div>
    </div>
  `).join("");
}

function escapeHtml(text) {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderAnalysis(data) {
  // 위험음이 오면 WebSocket 메시지를 받은 그 순간 바로 DOM을 변경
  requestAnimationFrame(() => {
    setTheme(data.color);
    dangerText.textContent = levelLabel(data.danger_level);

    detectedName.textContent = data.alert_detected
      ? `⚠ ${data.display_name}`
      : data.display_name;

    yamnetLabel.textContent = data.yamnet_label || "-";
    confidence.textContent = `${Number(data.confidence || 0).toFixed(1)}%`;
    dangerScore.textContent = `${Number(data.danger_score || 0).toFixed(1)} / 100`;
    actionText.textContent = data.action || "-";

    repeatText.textContent = data.persistence > 1
      ? `같은 상황이 연속 ${data.persistence}회 감지되고 있습니다.`
      : "";

    renderTop5(data.top5);

    if (data.dangerous) {
      statusText.textContent = "위험 소리 즉시 감지";
      app.classList.remove("flash");
      // animation을 확실하게 재실행
      void app.offsetWidth;
      app.classList.add("flash");

      const now = Date.now();
      if (
        "vibrate" in navigator &&
        now - lastVibrationAt > 1800
      ) {
        navigator.vibrate([250, 120, 250]);
        lastVibrationAt = now;
      }
    } else if (data.alert_detected) {
      statusText.textContent = "생활 소리 감지";
    } else {
      statusText.textContent = "실시간 감지 중";
    }
  });
}

function mergedFloat32(chunks) {
  const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const merged = new Float32Array(total);
  let offset = 0;

  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }

  return merged;
}

async function startDetection() {
  clearError();
  startBtn.disabled = true;
  connectionText.textContent = "마이크 권한을 요청하는 중입니다...";

  try {
    // 음성 통화용 DSP가 경적/알람을 지울 수 있으므로 모두 끕니다.
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false
      }
    });

    audioContext = new AudioContext();
    await audioContext.resume();

    source = audioContext.createMediaStreamSource(stream);
    processor = audioContext.createScriptProcessor(2048, 1, 1);

    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    ws = new WebSocket(`${protocol}//${location.host}/ws`);
    ws.binaryType = "arraybuffer";

    ws.onopen = () => {
      ws.send(JSON.stringify({
        type: "config",
        sampleRate: audioContext.sampleRate,
        sensitivity: Number(sensitivitySelect.value)
      }));

      running = true;
      startBtn.disabled = false;
      startBtn.textContent = "⏹ 실시간 소리 감지 끄기";
      liveBadge.textContent = "LIVE";
      liveBadge.classList.remove("off");
      liveBadge.classList.add("on");
      connectionText.textContent = "마이크 입력을 YAMNet으로 실시간 분석 중입니다.";
      statusText.textContent = "실시간 감지 중";
    };

    ws.onmessage = (event) => {
      const data = JSON.parse(event.data);

      if (data.type === "analysis") {
        renderAnalysis(data);
      } else if (data.type === "error") {
        showError(data.message);
      }
    };

    ws.onerror = () => {
      showError("서버와 WebSocket 연결에 문제가 있습니다.");
    };

    ws.onclose = () => {
      if (running) {
        connectionText.textContent = "서버 연결이 종료되었습니다.";
      }
    };

    processor.onaudioprocess = (event) => {
      if (!running || !ws || ws.readyState !== WebSocket.OPEN) {
        return;
      }

      const input = event.inputBuffer.getChannelData(0);
      const copy = new Float32Array(input);

      chunks.push(copy);
      pendingSamples += copy.length;

      // 약 0.10초마다 작은 chunk로 보내 서버가 빨리 window를 채우게 함
      const sendThreshold = Math.max(
        2048,
        Math.floor(audioContext.sampleRate * 0.08)
      );

      if (pendingSamples >= sendThreshold) {
        const merged = mergedFloat32(chunks);
        ws.send(merged.buffer);
        chunks = [];
        pendingSamples = 0;
      }
    };

    source.connect(processor);
    processor.connect(audioContext.destination);

  } catch (error) {
    showError(`마이크 시작 오류: ${error.message}`);
    await stopDetection();
  } finally {
    startBtn.disabled = false;
  }
}

async function stopDetection() {
  running = false;

  if (processor) {
    processor.onaudioprocess = null;
    try { processor.disconnect(); } catch {}
  }
  if (source) {
    try { source.disconnect(); } catch {}
  }
  if (stream) {
    stream.getTracks().forEach(track => track.stop());
  }
  if (ws) {
    try { ws.close(); } catch {}
  }
  if (audioContext && audioContext.state !== "closed") {
    try { await audioContext.close(); } catch {}
  }

  ws = null;
  stream = null;
  audioContext = null;
  source = null;
  processor = null;
  chunks = [];
  pendingSamples = 0;

  liveBadge.textContent = "OFF";
  liveBadge.classList.remove("on");
  liveBadge.classList.add("off");
  startBtn.textContent = "🎤 실시간 소리 감지 시작";
  connectionText.textContent = "감지가 중지되었습니다.";
  statusText.textContent = "감지 중지";
}

startBtn.addEventListener("click", async () => {
  if (running) {
    await stopDetection();
  } else {
    await startDetection();
  }
});

sensitivitySelect.addEventListener("change", () => {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({
      type: "config",
      sampleRate: audioContext?.sampleRate || 48000,
      sensitivity: Number(sensitivitySelect.value)
    }));
  }
});
