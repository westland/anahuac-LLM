# Universidad Anáhuac Mayab · Plataforma de los Seis Agentes de IA (`anahuac-agentes.com`)

**Ruta de Emprendimiento · 2.º y 4.º Semestre · Ciclo 202710**  
**© J. Christopher Westland, todos los derechos reservados**

## Arquitectura
- **Dominio en Producción:** `https://anahuac-agentes.com/` (Hetzner CX23 `89.167.22.10`, servicio `anahuac-six-agents.service` en puerto `127.0.0.1:8090`).
- **Cerebro LLM Primario (Chicago Dual-Titan Ollama `100.77.93.2:11434` sobre Tailscale + Respaldo Automático DeepInfra):**
  - **Voz en vivo Tavus FastSync (`num_ctx=2048`, `turn_taking_patience="low"`, KV-cache persistente):** `consumer-llm-q4` (`Q4_K_M` LoRA, Camila & Valeria) y `gim-llm-q4` (`Q4_K_M` LoRA, Diego, Mateo, León & Alex) — ambos residentes en VRAM junto con las versiones `Q8_0` (`12.12 GB / 24 GB`).
  - **Chat web y análisis profundo (`num_ctx=4096`):** `consumer-llm` (`Q8_0` LoRA, 9 bases INEGI + `pulse-mexico` + GIM Cap. 1–6) y `gim-llm` (`Q8_0` LoRA, 632 págs. GIM/GGI 3e).
  - **Respaldo Automático + Evaluación Multimodal Fase 2:** DeepInfra Serverless (`Qwen/Qwen2.5-72B-Instruct` y `google/gemma-4-26B-A4B-it` vía `/etc/anahuac-six-agents.env`, `chmod 600`).
- **Bases Locales Citation-RAG & INEGI (<25 ms, SQLite FTS5 solo lectura):**
  - `/opt/anahuac-six-agents/rag_dbs/consumer_citation_rag.db` (`3,543` registros citados) + `/opt/pulse-mexico-innovations/anahuac_opportunity_register.db` (`1,559` registros vivos) para **Camila (2.º)** y **Valeria (4.º)**.
  - `/opt/anahuac-six-agents/rag_dbs/gim_citation_rag.db` (`632` páginas bilingües EN+ES) para **Diego, Mateo, León y Alex**.
- **Base Privada de Largo Plazo:** `/opt/anahuac-six-agents/anahuac_six_agents_private.db` con archivo docente y purga de fin de semestre (Mayo 2027) únicamente bajo confirmación explícita (`CONFIRMAR-PURGA-202710`).

## Los Seis Agentes (Menús Desplegables 1 a 6)
1. **Camila** (Ideación · 2.º Sem.) — Réplica stock Tavus `Maya` (`r1ce7f5b22d4`) · INEGI/SQLite + Matriz D/F/V + Reto HMW + Minuta PDF.
2. **Valeria** (Ideación · 4.º Sem.) — Réplica stock Tavus `Anna - Professional` (`rf4e9d9790f0`) · INEGI/SQLite + Supuestos por Riesgo + D/F/V con Certeza + Minuta PDF.
3. **Diego** (Coaching · 2.º Sem.) — Réplica stock Tavus `Lucas - Studio` (`r3f4182ef554`) · Prototipo V0–V2 + Backlog Priorizado (máx. 3 *Debe*/semana) + Minuta PDF.
4. **Mateo** (Coaching · 4.º Sem.) — Réplica stock Tavus `Mateo` (`rbb3d627a705`, voz `v5afffb3826f5`) · Perfil vigente conservado intacto + Minuta PDF descargable.
5. **León** (Evaluador Fase 2 · 2.º Sem.) — Réplica stock Tavus `Daniel - Library` (`rc39f215e8cb`) · Evaluación doble pase MP4/ZIP/YouTube/Drive/OneDrive → Top 80 + Avatar en vivo.
6. **Alex** (Evaluadora Fase 2 · 4.º Sem.) — Réplica stock Tavus `Audrey` (`r8fbdfb197a8`) · Evaluación doble pase MP4/ZIP/YouTube/Drive/OneDrive → Top 80 + Avatar en vivo.
