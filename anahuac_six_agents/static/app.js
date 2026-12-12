/* Portal de los Seis Agentes de IA · Universidad Anáhuac Mayab (202710)
   © J. Christopher Westland, todos los derechos reservados */

let BOOTSTRAP = null;
const SESSIONS = {}; // agent_key -> session_id
const ACTIVE_CONVS = {}; // agent_key -> conversation_id
const TTS_ENABLED = {}; // agent_key -> boolean (🔊 Leer en voz alta)
const FEMALE_AGENTS = new Set(["camila", "valeria", "alex"]);

function toggleSpeakAloud(key) {
  TTS_ENABLED[key] = !TTS_ENABLED[key];
  const btn = document.getElementById(`tts-btn-${key}`);
  if (btn) {
    btn.classList.toggle("active", !!TTS_ENABLED[key]);
    btn.textContent = TTS_ENABLED[key] ? "🔊 Voz alta: ON" : "🔇 Voz alta: OFF";
  }
  if (!TTS_ENABLED[key] && window.speechSynthesis) {
    window.speechSynthesis.cancel();
  }
}

function speakSpanishReply(key, text) {
  if (!TTS_ENABLED[key] || !window.speechSynthesis || !text) return;
  if (ACTIVE_CONVS[key]) return; // Nunca hablar encima de una videollamada Tavus activa
  try {
    window.speechSynthesis.cancel();
    const clean = String(text).replace(/[*_`#]/g, "").trim();
    const utter = new SpeechSynthesisUtterance(clean);
    utter.lang = "es-MX";
    utter.rate = 1.02;
    const voices = window.speechSynthesis.getVoices() || [];
    const esVoices = voices.filter((v) => (v.lang || "").toLowerCase().startsWith("es"));
    if (esVoices.length) {
      const wantFemale = FEMALE_AGENTS.has(key);
      const preferred = esVoices.find((v) => {
        const n = (v.name || "").toLowerCase();
        return wantFemale
          ? /dalia|sabina|paulina|helena|laura|monica|sofia|female|mujer/.test(n)
          : /jorge|raul|pablo|diego|carlos|alvaro|male|hombre/.test(n);
      });
      utter.voice = preferred || esVoices.find((v) => (v.lang || "").toLowerCase() === "es-mx") || esVoices[0];
    }
    window.speechSynthesis.speak(utter);
  } catch (_) {}
}

function renderPreviewVideoHTML(videoUrl) {
  return `
    <video src="${esc(videoUrl)}" autoplay loop muted playsinline></video>
    <div class="preview-audio-badge">🔇 Vista previa (sin audio) — haz clic abajo para iniciar llamada</div>
  `;
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

async function initPortal() {
  try {
    const res = await fetch("/api/agents/bootstrap");
    BOOTSTRAP = await res.json();
    renderStatusBadges();
    renderQuickJumpBar();
    renderSixDropdowns();
    loadEvaluatorResults("leon");
    loadEvaluatorResults("alex");
  } catch (err) {
    document.getElementById("six-agents-accordions").innerHTML =
      `<div class="loading-box">Error al conectar con el servidor: ${esc(err.message)}</div>`;
  }
}

function renderStatusBadges() {
  const t = BOOTSTRAP.llm || BOOTSTRAP.titan || {};
  const tEl = document.getElementById("badge-titan");
  if (t.chicago_online) {
    const chMods = (t.chicago_models || t.models || []).slice(0, 3).join(", ");
    const fbTxt = t.deepinfra_fallback_ready ? " · Respaldo DeepInfra" : "";
    tEl.textContent = `⚡ Chicago Dual-Titan Online (${chMods}${fbTxt})`;
    tEl.className = "pill ok";
  } else if (t.online) {
    const shortModels = (t.models || []).map((m) => String(m).split("/").pop()).slice(0, 2).join(", ");
    tEl.textContent = `⚡ Respaldo DeepInfra Activo (${shortModels})`;
    tEl.className = "pill ok";
  } else {
    tEl.textContent = "⚡ Motor IA: Modo respaldo";
    tEl.className = "pill warn";
  }

  const db = BOOTSTRAP.inegi_sqlite || {};
  const srag = BOOTSTRAP.specialized_rag || {};
  const cDocs = (srag.consumer_rag && srag.consumer_rag.docs) || 0;
  const gPages = (srag.gim_rag && srag.gim_rag.pages) || 0;
  const totalRag = (db.total_records || 0) + cDocs + gPages;
  const iEl = document.getElementById("badge-inegi");
  iEl.textContent = (db.connected || cDocs > 0)
    ? `📊 INEGI + Citation-RAG (${totalRag.toLocaleString("es-MX")} registros · consumer + GIM 3e)`
    : "📊 INEGI + SQLite: sin conexión";
  iEl.className = "pill " + ((db.connected || cDocs > 0) ? "ok" : "warn");

  const st = (BOOTSTRAP.storage && BOOTSTRAP.storage.counts) || {};
  const sEl = document.getElementById("badge-storage");
  sEl.textContent = `🗄️ Archivo Privado Hetzner: ${st.sessions || 0} sesiones · ${st.minutas || 0} minutas PDF · ${st.video_evaluations || 0} videopitches`;
  sEl.className = "pill ok";
}

function renderQuickJumpBar() {
  const bar = document.getElementById("quick-jump-bar");
  bar.innerHTML = BOOTSTRAP.agents
    .map(
      (a) =>
        `<button class="jump-btn" style="background:${a.color_hex}" onclick="openAgentMenu('${a.key}')">
          ${a.badge_emoji} ${a.order}. ${esc(a.name)} (${a.semester}.º)
        </button>`
    )
    .join("");
}

function openAgentMenu(key) {
  const el = document.getElementById(`dropdown-${key}`);
  if (el) {
    el.open = true;
    el.scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function renderSixDropdowns() {
  const wrap = document.getElementById("six-agents-accordions");
  wrap.innerHTML = BOOTSTRAP.agents.map((a, idx) => buildAgentDropdownHTML(a, idx === 0)).join("");
}

function buildAgentDropdownHTML(a, openByDefault) {
  const isEval = a.mode === "evaluator_and_live";
  const sessionOpts = (a.sessions || [])
    .map((s) => `<option value="${esc(s)}">${esc(s)}</option>`)
    .join("");

  const modelChip = a.chicago_model ? `<span class="tag-chip">🧠 ${esc(a.chicago_model)}</span>` : "";
  const extraNote = modelChip + (a.uses_inegi_sqlite
    ? `<span class="tag-chip">📊 INEGI + consumer-RAG</span>`
    : a.generates_minuta
    ? `<span class="tag-chip">📚 GIM 3e RAG · Minuta PDF</span>`
    : `<span class="tag-chip">⚖️ GIM 3e · Doble Pase + Top 80</span>`);

  const bodyHtml = isEval
    ? buildEvaluatorBodyHTML(a, sessionOpts)
    : buildConversationalBodyHTML(a, sessionOpts);

  return `
    <details id="dropdown-${a.key}" class="agent-dropdown" style="--agent-color:${a.color_hex};--agent-bg:${a.color_bg}" ${openByDefault ? "open" : ""}>
      <summary class="agent-summary">
        <div class="sum-left">
          <img class="sum-avatar-thumb" src="${esc(a.image_url)}" onerror="this.style.display='none'" alt="${esc(a.name)}" />
          <div>
            <div class="sum-title">${a.badge_emoji} ${esc(a.display_title)}</div>
            <div class="sum-meta">${esc(a.short_role)} · <b>Entregable:</b> ${esc(a.deliverable)}</div>
          </div>
        </div>
        <div class="sum-right">
          ${extraNote}
          <span class="tag-chip">Avatar: ${esc(a.replica_stock_name)}</span>
          <span class="chevron-pill">Abrir / Cerrar Menú ▾</span>
        </div>
      </summary>
      <div class="agent-body">
        ${bodyHtml}
      </div>
    </details>
  `;
}

function buildTeamMetaBar(a, sessionOpts) {
  return `
    <div class="team-form-grid">
      <div class="field-group">
        <label>Nombre del equipo (sin datos personales)</label>
        <input type="text" id="team-${a.key}" placeholder="Ej. Equipo Jaguar Verde" value="Equipo Anáhuac" />
      </div>
      <div class="field-group">
        <label>Integrantes (solo nombres)</label>
        <input type="text" id="members-${a.key}" placeholder="Ej. Ana, Luis, Sofía" />
      </div>
      <div class="field-group">
        <label>Proyecto / Idea</label>
        <input type="text" id="project-${a.key}" placeholder="Ej. Filtro solar anticaliza" />
      </div>
      <div class="field-group">
        <label>Categoría</label>
        <select id="cat-${a.key}">
          <option value="Emprendimiento">Emprendimiento</option>
          <option value="Innovación">Innovación</option>
          <option value="Emprendimiento Social">Emprendimiento Social</option>
          ${a.key === "camila" ? '<option value="Aún no sé">Aún no sé</option>' : ""}
        </select>
      </div>
      <div class="field-group">
        <label>Sesión de la Planeación</label>
        <select id="ses-${a.key}">${sessionOpts}</select>
      </div>
    </div>
  `;
}

function buildAvatarAndChatSplit(a) {
  const minutaBtns = a.generates_minuta
    ? `
      <button class="btn-pdf" onclick="generateMinutaPDF('${a.key}', false)">📄 Generar y Descargar Minuta PDF</button>
      <button class="btn-secondary" onclick="generateMinutaPDF('${a.key}', true)">Minuta Parcial</button>
    `
    : "";

  const quickTips =
    a.key === "camila"
      ? `<button class="btn-secondary" onclick="sendQuick('${a.key}', 'Aún no tenemos ninguna idea escrita, ¿nos ayudas con un reto?')">Sin ideas (Reto HMW)</button>`
      : a.key === "valeria"
      ? `<button class="btn-secondary" onclick="sendQuick('${a.key}', 'Aquí está nuestro pitch de 1 minuto y nuestros 5 supuestos principales: ')">Iniciar 1-min Pitch</button>`
      : a.key === "diego"
      ? `<button class="btn-secondary" onclick="sendQuick('${a.key}', 'Queremos revisar nuestro prototipo V0 y priorizar el backlog de esta semana.')">Revisar Prototipo + Backlog</button>`
      : a.key === "mateo"
      ? `<button class="btn-secondary" onclick="sendQuick('${a.key}', 'Hola Mateo, estamos listos para presentar nuestro pitch de 3 minutos.')">Iniciar Ensayo de Pitch</button>`
      : `<button class="btn-secondary" onclick="sendQuick('${a.key}', 'Queremos ensayar qué evidencias observables debe mostrar nuestro videopitch de 5 minutos.')">Ensayar Evidencias Fase 2</button>`;

  const rubricMini =
    a.key === "diego"
      ? `<div class="rubric-mini-card"><b>Rúbrica Fase 1 (2.º · 11 criterios):</b> Problema 5% · Usuario 5% · Propuesta de valor 15% · Creatividad 20% · Prototipo 10% · Funciones 5% · Elementos 5% · Dominio 5% · Capacidad técnica 15% · Presentación 5% · Esfuerzo 10%. <i>Regla Backlog: máx. 3 «Debe» por semana.</i></div>`
      : a.key === "mateo"
      ? `<div class="rubric-mini-card"><b>Mateo vigente (4.º · Fase 1 · 11 criterios):</b> Problema claro 10% · Real 5% · Mercado 5% · Usuario 5% · Tendencia 5% · Creatividad 20% · Ventaja competitiva 15% · Dominio 3% · Cap. técnica 15% · Presentación 5% · Esfuerzo 12%. <i>Única adición: Minuta PDF descargable (A1–A10 + B1–B8).</i></div>`
      : a.uses_inegi_sqlite
      ? `<div id="rag-box-${a.key}" class="rag-card"><b>📊 Evidencia INEGI / SQLite en Vivo:</b> En cuanto el equipo mencione su idea o sector, aquí verás los registros reales de INEGI DENUE/SAIC/ENIGH, DataMéxico y MexConsumerPulse consultados (con fuente y año).</div>`
      : "";

  return `
    <div class="studio-split">
      <div>
        <div class="avatar-card">
          <div class="video-stage" id="stage-${a.key}">
            ${renderPreviewVideoHTML(a.video_url)}
          </div>
          <div class="avatar-controls">
            <div class="btn-row">
              <button class="btn-primary" onclick="launchTavusCall('${a.key}', false)">🎥 Iniciar Videollamada Tavus (1 h)</button>
              <button class="btn-secondary" onclick="endTavusCall('${a.key}')">⏹ Cerrar Sala</button>
            </div>
            <div class="btn-row">
              ${minutaBtns}
            </div>
            <div id="room-status-${a.key}" style="font-size:0.78rem;color:#D4D4D8;">
              Avatar Tavus listo (${esc(a.replica_stock_name)} · Español · DeepInfra AI).
            </div>
          </div>
        </div>
        <div id="minuta-bar-${a.key}" class="minuta-result-bar hidden"></div>
        ${rubricMini}
      </div>

      <div class="chat-panel">
        <div class="chat-header">
          <span>💬 Sesión Interactiva con ${esc(a.name)} (Chat / Voz sin cámara)</span>
          <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
            ${quickTips}
            <button id="tts-btn-${a.key}" class="tts-toggle-btn" title="Activar o desactivar lectura en voz alta del chat" onclick="toggleSpeakAloud('${a.key}')">🔇 Voz alta: OFF</button>
            <button class="btn-secondary" title="Dictar con micrófono" onclick="startVoiceInput('${a.key}')">🎤 Voz</button>
          </div>
        </div>
        <div class="chat-log" id="chat-log-${a.key}">
          <div class="msg assistant">${esc(a.default_greeting)}</div>
        </div>
        <div class="chat-input-bar">
          <input type="text" id="chat-input-${a.key}"
            placeholder="Escribe aquí tu respuesta (o escribe «generar minuta» al terminar)…"
            onkeydown="if(event.key==='Enter') sendChatTurn('${a.key}')" />
          <button class="btn-primary" onclick="sendChatTurn('${a.key}')">Enviar ➤</button>
        </div>
      </div>
    </div>
  `;
}

function buildConversationalBodyHTML(a, sessionOpts) {
  return buildTeamMetaBar(a, sessionOpts) + buildAvatarAndChatSplit(a);
}

function buildEvaluatorBodyHTML(a, sessionOpts) {
  return `
    <div class="eval-tabs">
      <button class="eval-tab-btn active" id="tabbtn-eval-${a.key}" onclick="switchEvalTab('${a.key}','eval')">
        ⚖️ Evaluador de Videopitch Fase 2 (~150 Videos → Top 80)
      </button>
      <button class="eval-tab-btn" id="tabbtn-live-${a.key}" onclick="switchEvalTab('${a.key}','live')">
        🎥 Videollamada en Vivo con ${esc(a.name)} (Comité / Ensayo Fase 2)
      </button>
    </div>

    <div id="pane-eval-${a.key}" class="eval-pane">
      <div class="eval-grid">
        <div class="subcard">
          <h4>1. Evaluar un Videopitch (MP4 o Enlace YouTube / Google Drive / OneDrive)</h4>
          <div class="team-form-grid" style="grid-template-columns:1fr 1fr;margin-bottom:8px;">
            <div class="field-group">
              <label>Nombre del equipo</label>
              <input type="text" id="ev-team-${a.key}" placeholder="Ej. EcoKárstico Mérida" />
            </div>
            <div class="field-group">
              <label>Integrantes (solo nombres)</label>
              <input type="text" id="ev-members-${a.key}" placeholder="Ej. Carla, Diego, Mateo" />
            </div>
            <div class="field-group">
              <label>Categoría Oficial Fase 2</label>
              <select id="ev-cat-${a.key}">
                <option value="Emprendimiento">Emprendimiento</option>
                <option value="Innovación">Innovación</option>
                <option value="Emprendimiento Social">Emprendimiento Social (Sec. 11)</option>
              </select>
            </div>
            <div class="field-group">
              <label>Archivo MP4 (opcional si pegas enlace)</label>
              <input type="file" id="ev-file-${a.key}" accept="video/mp4,video/*" />
            </div>
          </div>
          <div class="field-group" style="margin-bottom:8px;">
            <label>O enlace de YouTube / Google Drive / OneDrive</label>
            <input type="text" id="ev-url-${a.key}" placeholder="https://youtu.be/... o https://drive.google.com/file/d/... o OneDrive" />
          </div>
          <details style="margin-bottom:8px;font-size:0.8rem;">
            <summary style="cursor:pointer;color:#52525B;font-weight:600;">Opcional: Modo prueba rápida con transcripción (calibración sin archivo binario)</summary>
            <textarea id="ev-transcript-${a.key}" rows="3" style="width:100%;margin-top:6px;padding:6px;border-radius:6px;border:1px solid #D4D4D8;" placeholder="[00:10] Presentamos el problema... [01:30] Aquí se ve el prototipo funcionando con 6 usuarios..."></textarea>
          </details>
          <button class="btn-primary" onclick="evaluateSingleVideo('${a.key}')">⚖️ Ejecutar Doble Evaluación Independiente</button>
          <div id="ev-single-status-${a.key}" class="muted" style="margin-top:8px;"></div>
        </div>

        <div class="subcard">
          <h4>2. Evaluación por Lote (~150 Videos · ZIP de MP4 o Lista CSV de Enlaces)</h4>
          <div class="field-group" style="margin-bottom:8px;">
            <label>Categoría por defecto (para MP4 dentro de ZIP)</label>
            <select id="batch-cat-${a.key}">
              <option value="Emprendimiento">Emprendimiento</option>
              <option value="Innovación">Innovación</option>
              <option value="Emprendimiento Social">Emprendimiento Social</option>
            </select>
          </div>
          <div class="field-group" style="margin-bottom:8px;">
            <label>Subir archivo .ZIP con múltiples MP4</label>
            <input type="file" id="batch-zip-${a.key}" accept=".zip" />
          </div>
          <div class="field-group" style="margin-bottom:8px;">
            <label>Y/o pegar lista CSV: <code>Equipo, Integrantes, Categoría, URL YouTube/Drive/OneDrive</code></label>
            <textarea id="batch-csv-${a.key}" rows="4" placeholder="Equipo Alfa, Ana y Luis, Emprendimiento, https://youtu.be/xxxxx&#10;Equipo Beta, Sofía y Juan, Innovación, https://drive.google.com/file/d/xxxxx/view"></textarea>
          </div>
          <button class="btn-accent" onclick="startBatchEvaluation('${a.key}')">🚀 Iniciar Lote en Segundo Plano</button>
          <div id="batch-status-${a.key}" class="muted" style="margin-top:8px;"></div>
        </div>
      </div>

      <div class="subcard" style="background:#fff;">
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;">
          <h4 style="margin:0;">🏆 Ranking Propuesta Top 80 · ${a.semester}.º Semestre (La decisión final es del Comité del UChallenge)</h4>
          <div class="btn-row">
            <button class="btn-secondary" onclick="loadEvaluatorResults('${a.key}')">🔄 Actualizar Tabla</button>
            <a class="btn-accent" href="/api/agents/video/export/${a.key}.xlsx">📊 Exportar Excel (.xlsx)</a>
            <a class="btn-secondary" href="/api/agents/video/export/${a.key}.csv">📄 Exportar CSV</a>
          </div>
        </div>
        <div class="kpi-strip" id="eval-kpis-${a.key}"></div>
        <div class="data-table-wrap" id="eval-table-${a.key}">
          <p class="muted">Aún no hay videopitch evaluados para ${esc(a.name)}.</p>
        </div>
      </div>
    </div>

    <div id="pane-live-${a.key}" class="eval-pane hidden">
      ${buildTeamMetaBar(a, sessionOpts)}
      ${buildAvatarAndChatSplit(a)}
    </div>
  `;
}

function switchEvalTab(key, which) {
  document.getElementById(`pane-eval-${key}`).classList.toggle("hidden", which !== "eval");
  document.getElementById(`pane-live-${key}`).classList.toggle("hidden", which !== "live");
  document.getElementById(`tabbtn-eval-${key}`).classList.toggle("active", which === "eval");
  document.getElementById(`tabbtn-live-${key}`).classList.toggle("active", which === "live");
}

function getTeamMeta(key) {
  return {
    team_name: (document.getElementById(`team-${key}`)?.value || "Equipo Anáhuac").trim(),
    members_text: (document.getElementById(`members-${key}`)?.value || "").trim(),
    project_name: (document.getElementById(`project-${key}`)?.value || "").trim(),
    category: document.getElementById(`cat-${key}`)?.value || "Emprendimiento",
    session_label: document.getElementById(`ses-${key}`)?.value || "",
  };
}

async function launchTavusCall(key, forceNew) {
  const statusEl = document.getElementById(`room-status-${key}`);
  statusEl.textContent = "Conectando sala Tavus en español con DeepInfra AI…";
  const meta = getTeamMeta(key);
  try {
    const res = await fetch("/api/agents/launch-room", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        agent_key: key,
        session_id: SESSIONS[key] || null,
        force_new: forceNew,
        ...meta,
      }),
    });
    const data = await res.json();
    if (!res.ok || !data.success) {
      statusEl.textContent = `⚠ No se pudo abrir la videollamada: ${data.error || "Error"}`;
      return;
    }
    SESSIONS[key] = data.session_id;
    ACTIVE_CONVS[key] = data.conversation_id;
    if (window.speechSynthesis) window.speechSynthesis.cancel();
    const stage = document.getElementById(`stage-${key}`);
    stage.innerHTML = `<iframe src="${esc(data.conversation_url)}" allow="camera; microphone; fullscreen; autoplay; display-capture"></iframe>`;
    statusEl.innerHTML = `🟢 Sala en vivo activa (${esc(data.conversation_id)}) · <a href="${esc(data.conversation_url)}" target="_blank" style="color:#FDE68A;">Abrir en pantalla completa ↗</a>`;
  } catch (err) {
    statusEl.textContent = `⚠ Error de red: ${err.message}`;
  }
}

async function endTavusCall(key) {
  const agent = BOOTSTRAP.agents.find((x) => x.key === key);
  await fetch("/api/agents/end-room", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ agent_key: key, conversation_id: ACTIVE_CONVS[key] || null }),
  });
  ACTIVE_CONVS[key] = null;
  if (agent) {
    document.getElementById(`stage-${key}`).innerHTML = renderPreviewVideoHTML(agent.video_url);
    document.getElementById(`room-status-${key}`).textContent =
      "Sala cerrada. Puedes generar tu Minuta PDF con lo conversado en la sesión.";
  }
}

function appendChatBubble(key, role, text) {
  const log = document.getElementById(`chat-log-${key}`);
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}

function sendQuick(key, prompt) {
  const inp = document.getElementById(`chat-input-${key}`);
  inp.value = prompt;
  sendChatTurn(key);
}

async function sendChatTurn(key) {
  const inp = document.getElementById(`chat-input-${key}`);
  const text = (inp.value || "").trim();
  if (!text) return;
  inp.value = "";
  appendChatBubble(key, "user", text);

  const meta = getTeamMeta(key);
  try {
    const res = await fetch("/api/agents/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        agent_key: key,
        session_id: SESSIONS[key] || null,
        message: text,
        ...meta,
      }),
    });
    const data = await res.json();
    SESSIONS[key] = data.session_id;
    if (data.pii_redacted && data.pii_redacted.length) {
      appendChatBubble(key, "system-note", `🔒 Privacidad: se redactó automáticamente (${data.pii_redacted.join(", ")}).`);
    }
    if (data.do_it_for_me_count >= 3) {
      appendChatBubble(key, "system-note", `⚠ Aviso pedagógico: 3+ solicitudes de «hazlo por mí» registradas en B8 para el profesor.`);
    }
    appendChatBubble(key, "assistant", data.reply || "Sin respuesta.");
    speakSpanishReply(key, data.reply || "");

    if (data.minuta) {
      showMinutaDownloadBar(key, data.minuta);
    }
    if (data.rag_highlights) {
      renderRagHighlights(key, data.rag_highlights);
    }
  } catch (err) {
    appendChatBubble(key, "system-note", `Error: ${err.message}`);
  }
}

function renderRagHighlights(key, rag) {
  const box = document.getElementById(`rag-box-${key}`);
  if (!box) return;
  const parts = ["<b>📊 Evidencia INEGI / SQLite consultada en este turno:</b>"];
  (rag.benchmarks || []).forEach((b) => {
    parts.push(`<div>• <b>SCIAN ${esc(b.scian)} (${esc(b.sector)}):</b> Mérida ${b.merida} unid./100k hab. (arbitraje ${b.arbitrage}x) — <i>${esc(b.source)}</i></div>`);
  });
  (rag.pain_points || []).forEach((p) => {
    parts.push(`<div>• <b>Queja real (${esc(p.city)} · urg. ${p.urgency}/10):</b> «${esc(p.title)}» — <i>${esc(p.source)}</i></div>`);
  });
  (rag.opportunities || []).forEach((o) => {
    parts.push(`<div>• <b>Oportunidad [${esc(o.code)} · ${esc(o.scope)}]:</b> ${esc(o.concept)}</div>`);
  });
  box.innerHTML = parts.join("");
}

function showMinutaDownloadBar(key, m) {
  const bar = document.getElementById(`minuta-bar-${key}`);
  if (!bar) return;
  bar.classList.remove("hidden");
  bar.innerHTML = `
    ✅ <b>Minuta Oficial PDF lista y guardada en archivo privado:</b> <code>${esc(m.filename)}</code>
    · Semáforo docente: <b>${esc(m.semaforo)}</b>
    <div style="margin-top:6px;">
      <a class="btn-accent" href="${esc(m.download_url)}" target="_blank">⬇️ Descargar PDF (${esc(m.filename)})</a>
    </div>
  `;
}

async function generateMinutaPDF(key, isPartial) {
  const bar = document.getElementById(`minuta-bar-${key}`);
  bar.classList.remove("hidden");
  bar.innerHTML = "⏳ Sintetizando Minuta PDF oficial (Parte A equipo + Parte B profesor en 4 partes) con DeepInfra AI…";
  if (!SESSIONS[key]) {
    // Initialize session first with meta
    const meta = getTeamMeta(key);
    const initRes = await fetch("/api/agents/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ agent_key: key, message: "Hola, registramos el inicio de nuestra sesión.", ...meta }),
    });
    const initData = await initRes.json();
    SESSIONS[key] = initData.session_id;
  }
  try {
    const res = await fetch("/api/agents/minuta/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: SESSIONS[key], is_partial: isPartial }),
    });
    const data = await res.json();
    if (!res.ok) {
      bar.innerHTML = `⚠ ${esc(data.detail || "No se pudo generar la minuta.")}`;
      return;
    }
    showMinutaDownloadBar(key, data);
  } catch (err) {
    bar.innerHTML = `⚠ Error: ${esc(err.message)}`;
  }
}

function startVoiceInput(key) {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SR) {
    alert("Tu navegador no soporta dictado por voz. Usa Chrome o Edge.");
    return;
  }
  const rec = new SR();
  rec.lang = "es-MX";
  rec.onresult = (e) => {
    const transcript = e.results[0][0].transcript;
    document.getElementById(`chat-input-${key}`).value = transcript;
    sendChatTurn(key);
  };
  rec.start();
}

// --- EVALUADORES FASE 2 (LEÓN Y ALEX) ---

async function evaluateSingleVideo(key) {
  const statusEl = document.getElementById(`ev-single-status-${key}`);
  const team = (document.getElementById(`ev-team-${key}`).value || "").trim();
  const members = (document.getElementById(`ev-members-${key}`).value || "").trim();
  const cat = document.getElementById(`ev-cat-${key}`).value;
  const url = (document.getElementById(`ev-url-${key}`).value || "").trim();
  const tr = (document.getElementById(`ev-transcript-${key}`).value || "").trim();
  const fileInp = document.getElementById(`ev-file-${key}`);
  if (!team) {
    statusEl.textContent = "⚠ Escribe el nombre del equipo.";
    return;
  }
  if (!url && !tr && !(fileInp.files && fileInp.files.length)) {
    statusEl.textContent = "⚠ Sube un archivo MP4, pega un enlace (YouTube/Drive/OneDrive) o escribe una transcripción de prueba.";
    return;
  }
  statusEl.textContent = "⏳ Procesando video (verificación técnica, transcripción MM:SS, visión Gemma 4 y doble evaluación independiente Qwen 2.5 72B en DeepInfra)…";
  const fd = new FormData();
  fd.append("agent_key", key);
  fd.append("team_name", team);
  fd.append("members_text", members);
  fd.append("category", cat);
  fd.append("video_url", url);
  fd.append("manual_transcript", tr);
  if (fileInp.files && fileInp.files[0]) fd.append("video_file", fileInp.files[0]);

  try {
    const res = await fetch("/api/agents/video/evaluate", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      statusEl.textContent = `⚠ Error: ${data.detail || "Fallo en evaluación"}`;
      return;
    }
    const ev = data.evaluation;
    statusEl.innerHTML = `✅ <b>${esc(ev.team_name)}</b> evaluado: <b>${ev.weighted_score}/5.00</b> · Estado: <b>${esc(ev.proposal_status)}</b> · 3.ª eval: ${ev.needs_third_pass ? "Sí (mediana)" : "No"}`;
    loadEvaluatorResults(key);
  } catch (err) {
    statusEl.textContent = `⚠ Error de red: ${err.message}`;
  }
}

async function startBatchEvaluation(key) {
  const statusEl = document.getElementById(`batch-status-${key}`);
  const fd = new FormData();
  fd.append("agent_key", key);
  fd.append("default_category", document.getElementById(`batch-cat-${key}`).value);
  fd.append("urls_csv_text", document.getElementById(`batch-csv-${key}`).value || "");
  const zipInp = document.getElementById(`batch-zip-${key}`);
  if (zipInp.files && zipInp.files[0]) fd.append("batch_zip", zipInp.files[0]);

  statusEl.textContent = "⏳ Iniciando lote…";
  const res = await fetch("/api/agents/video/batch", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) {
    statusEl.textContent = `⚠ ${data.detail || "Error iniciando lote"}`;
    return;
  }
  const bid = data.batch.batch_id;
  pollBatch(key, bid);
}

async function pollBatch(key, bid) {
  const statusEl = document.getElementById(`batch-status-${key}`);
  const timer = setInterval(async () => {
    try {
      const r = await fetch(`/api/agents/video/batch/${bid}`);
      const job = await r.json();
      statusEl.textContent = `Lote ${bid}: ${job.completed}/${job.total} evaluados (${job.status}) · Actual: ${job.current_team || "—"}`;
      if (job.status === "completed" || job.status === "error") {
        clearInterval(timer);
        loadEvaluatorResults(key);
      }
    } catch {
      clearInterval(timer);
    }
  }, 3000);
}

async function loadEvaluatorResults(key) {
  const res = await fetch(`/api/agents/video/results/${key}`);
  const data = await res.json();
  const rel = data.reliability || {};
  const kpiWrap = document.getElementById(`eval-kpis-${key}`);
  if (kpiWrap) {
    kpiWrap.innerHTML = `
      <div class="kpi-box"><div class="kpi-val">${rel.evaluados || 0}</div><div class="kpi-lbl">Videos Evaluados</div></div>
      <div class="kpi-box"><div class="kpi-val">${rel.porcentaje_tercera_evaluacion || 0}%</div><div class="kpi-lbl">Requirió 3.ª Eval.</div></div>
      <div class="kpi-box"><div class="kpi-val">${rel.diferencia_promedio_entre_pases || 0}</div><div class="kpi-lbl">Delta Promedio Pases</div></div>
      <div class="kpi-box"><div class="kpi-val">${rel.en_zona_revision || 0}</div><div class="kpi-lbl">Zona Revisión (#71–90 / Flags)</div></div>
      <div class="kpi-box"><div class="kpi-val">${rel.muestra_auditoria_10pct || 0}</div><div class="kpi-lbl">Auditoría 10 % Azar</div></div>
      <div class="kpi-box"><div class="kpi-val">${rel.problemas_tecnicos || 0}</div><div class="kpi-lbl">Problemas Técnicos</div></div>
    `;
  }
  const tblWrap = document.getElementById(`eval-table-${key}`);
  const rows = data.ranked || [];
  if (!rows.length) {
    tblWrap.innerHTML = `<p class="muted">Aún no hay videopitch evaluados en la base privada para ${key === "leon" ? "León (2.º)" : "Alex (4.º)"}.</p>`;
    return;
  }
  tblWrap.innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th># Gen.</th><th># Cat.</th><th>Equipo</th><th>Categoría</th><th>Puntaje</th>
          <th>Propuesta Comité</th><th>Aud. 10%</th><th>Marcas</th><th>Retroalimentación y Evidencia (MM:SS)</th>
        </tr>
      </thead>
      <tbody>
        ${rows
          .map((r) => {
            const criteriaRows = (r.final_scores || [])
              .map(
                (s) =>
                  `<li><b>C${s.id} (${s.weight}%): ${s.score}/5 [${esc(s.anchor_label)}] @ ${esc(s.minute)}</b> (P1:${s.pass1}/P2:${s.pass2}${s.pass3 ? `/P3:${s.pass3}` : ""}) — ${esc(s.evidence)}</li>`
              )
              .join("");
            return `
              <tr>
                <td><b>${r.rank_overall || "—"}</b></td>
                <td>${r.rank_in_category || "—"}</td>
                <td><b>${esc(r.team_name)}</b><br/><span class="muted">${esc(r.members_text)}</span></td>
                <td>${esc(r.category)}</td>
                <td><b>${Number(r.weighted_score || 0).toFixed(2)}</b></td>
                <td>${esc(r.proposal_status)}</td>
                <td>${r.audit_sample_10pct ? "🔍 SÍ" : "No"}</td>
                <td>${(r.flags || []).length ? esc(r.flags.join(", ")) : "—"}</td>
                <td>
                  <div style="white-space:pre-line;margin-bottom:4px;">${esc(r.feedback_team)}</div>
                  <details><summary style="cursor:pointer;color:#1D4ED8;font-weight:600;">Ver criterios y minutos MM:SS</summary>
                    <ul style="margin:4px 0 0 16px;padding:0;">${criteriaRows}</ul>
                  </details>
                </td>
              </tr>
            `;
          })
          .join("")}
      </tbody>
    </table>
  `;
}

// --- MODALES DE ADMINISTRACIÓN, PURGA CONFIRMADA Y SECCIÓN 11 ---

function openAdminModal() { document.getElementById("admin-modal").classList.remove("hidden"); }
function closeAdminModal() { document.getElementById("admin-modal").classList.add("hidden"); }

async function loadAdminArchive() {
  const pin = document.getElementById("admin-pin-input").value;
  const ag = document.getElementById("admin-filter-agent").value;
  const sem = document.getElementById("admin-filter-sem").value;
  const box = document.getElementById("admin-archive-content");
  const res = await fetch(`/api/agents/admin/archive?admin_pin=${encodeURIComponent(pin)}&agent_key=${encodeURIComponent(ag)}&semaforo=${encodeURIComponent(sem)}`);
  const data = await res.json();
  if (!res.ok) {
    box.innerHTML = `<p style="color:#B91C1C;font-weight:700;">⚠ ${esc(data.detail)}</p>`;
    return;
  }
  const minutas = data.minutas || [];
  const rows = minutas
    .map((m) => {
      const cls = m.semaforo === "Rojo" ? "badge-rojo" : m.semaforo === "Verde" ? "badge-verde" : "badge-amarillo";
      return `<tr>
        <td><span class="badge-sem ${cls}">${esc(m.semaforo)}</span></td>
        <td><b>${esc(m.agent_key.toUpperCase())}</b> (${m.semester}.º)</td>
        <td>${esc(m.team_name)}</td>
        <td>${esc(m.session_label)}</td>
        <td>${esc(m.created_at)}</td>
        <td><a class="btn-secondary" href="/api/agents/minuta/${esc(m.minuta_id)}/pdf" target="_blank">⬇️ PDF</a></td>
      </tr>`;
    })
    .join("");

  box.innerHTML = `
    <p><b>Minutas almacenadas (${minutas.length}):</b> 🔴 Rojo: ${data.storage.counts.minutas_rojo} · 🟡 Amarillo: ${data.storage.counts.minutas_amarillo} · 🟢 Verde: ${data.storage.counts.minutas_verde} · Sesiones totales: ${data.storage.counts.sessions}</p>
    <div class="data-table-wrap">
      <table class="data-table">
        <thead><tr><th>Semáforo</th><th>Agente</th><th>Equipo</th><th>Sesión</th><th>Fecha</th><th>Minuta PDF</th></tr></thead>
        <tbody>${rows || '<tr><td colspan="6">Sin minutas registradas con este filtro.</td></tr>'}</tbody>
      </table>
    </div>
  `;
}

async function previewPurge() {
  const pin = document.getElementById("admin-pin-input").value;
  const pbox = document.getElementById("purge-preview-box");
  const cform = document.getElementById("purge-confirm-form");
  const res = await fetch(`/api/agents/admin/purge-preview?admin_pin=${encodeURIComponent(pin)}`);
  const data = await res.json();
  pbox.classList.remove("hidden");
  if (!res.ok) {
    pbox.innerHTML = `<p style="color:#B91C1C;font-weight:700;">⚠ ${esc(data.detail)}</p>`;
    cform.classList.add("hidden");
    return;
  }
  const c = data.counts;
  pbox.innerHTML = `
    <div style="margin-top:8px;padding:10px;background:#fff;border:1px solid #FCA5A5;border-radius:8px;font-size:0.82rem;">
      <b>${esc(data.warning)}</b><br/>
      Conteo actual en Hetzner: <b>${c.sessions}</b> sesiones · <b>${c.messages}</b> mensajes · <b>${c.minutas}</b> minutas PDF · <b>${c.video_evaluations}</b> evaluaciones de videopitch.
    </div>
  `;
  cform.classList.remove("hidden");
}

async function executePurge() {
  const pin = document.getElementById("admin-pin-input").value;
  const scope = document.getElementById("purge-scope").value;
  const note = document.getElementById("purge-note").value;
  const checked = document.getElementById("purge-ask-checkbox").checked;
  const phrase = document.getElementById("purge-phrase-input").value;
  if (!checked) {
    alert("Debes marcar la casilla de confirmación explícita antes de borrar.");
    return;
  }
  const res = await fetch("/api/agents/admin/purge", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      admin_pin: pin,
      confirm_phrase: phrase,
      ask_confirmed: checked,
      scope,
      admin_note: note,
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    alert(`⚠ ${data.detail}`);
    return;
  }
  alert(`✅ Purga ejecutada y auditada (${data.scope}). PDFs eliminados: ${data.deleted_pdfs}.`);
  initPortal();
  loadAdminArchive();
}

function openSec11Modal() {
  document.getElementById("sec11-modal").classList.remove("hidden");
  if (BOOTSTRAP && BOOTSTRAP.section11) {
    document.getElementById("sec11-json-editor").value = JSON.stringify(BOOTSTRAP.section11, null, 2);
  }
}
function closeSec11Modal() { document.getElementById("sec11-modal").classList.add("hidden"); }

async function saveSection11Config() {
  const pin = document.getElementById("sec11-pin-input").value;
  let parsed;
  try {
    parsed = JSON.parse(document.getElementById("sec11-json-editor").value);
  } catch (e) {
    alert(`JSON inválido: ${e.message}`);
    return;
  }
  const res = await fetch("/api/agents/config/section11", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ admin_pin: pin, config: parsed }),
  });
  const data = await res.json();
  if (!res.ok) {
    alert(`⚠ ${data.detail}`);
    return;
  }
  BOOTSTRAP.section11 = data.config;
  alert("✅ Configuración de Sección 11 actualizada en vivo.");
}

async function runCalibrationCheck() {
  const out = document.getElementById("calibration-output");
  let recs;
  try {
    recs = JSON.parse(document.getElementById("calibration-json-input").value);
  } catch (e) {
    out.textContent = `⚠ JSON inválido: ${e.message}`;
    return;
  }
  const res = await fetch("/api/agents/video/calibrate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ records: recs }),
  });
  const data = await res.json();
  out.innerHTML = `
    <div style="padding:10px;background:#F4F4F5;border-radius:8px;">
      <b>Resultado de Calibración (Sec. 8.5):</b> ${esc(data.estado)}<br/>
      Coincidencia dentro de ±1 punto: <b>${data.coincidencia_mas_menos_1_pct}%</b> (umbral ≥ 80 %) ·
      MAE por criterio: <b>${data.mae_por_criterio}</b> ·
      Criterios comparados: <b>${data.criterios_comparados}</b>
    </div>
  `;
}

window.addEventListener("DOMContentLoaded", initPortal);
