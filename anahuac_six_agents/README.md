# Universidad Anáhuac Mayab · Plataforma de los Seis Agentes de IA (`anahuac-agentes.com`)

**Ruta de Emprendimiento · 2.º y 4.º Semestre · Ciclo 202710**  
**© J. Christopher Westland, todos los derechos reservados**

## Arquitectura
- **Dominio en Producción:** `https://anahuac-agentes.com/` (Hetzner CX23 `89.167.22.10`, servicio `anahuac-six-agents.service` en puerto `127.0.0.1:8090`).
- **Cerebro LLM y Visión (DeepInfra Serverless API · Cero dependencia del servidor en Chicago):**
  - `Qwen/Qwen2.5-72B-Instruct` vía `https://api.deepinfra.com/v1/openai` (clave protegida en `/etc/anahuac-six-agents.env` con `chmod 600`, o auto-leída localmente desde `COMEXUS PRESENT\.comexus_deepinfra.json`): Conversación en español en tiempo real para los 6 Avatares Tavus FastSync (`perception_model="off"`, `sparrow-2`, `tts_emotion_control=False`) a través del gateway SSE `https://89.167.22.10.sslip.io/api/agents/v1` (manteniendo en vivo RAG INEGI/SQLite, redacción PII y guardado de Minutas), chat web, síntesis JSON de Minutas PDF y doble evaluación independiente Fase 2.
  - `google/gemma-4-26B-A4B-it` (respaldo `google/gemma-3-27b-it`): Inspección visual multimodal de fotogramas clave de videopitch en DeepInfra (prototipo, demostración, PII visible).
- **Base INEGI / SQLite en Vivo:** Conexión solo lectura a `/opt/pulse-mexico-innovations/anahuac_opportunity_register.db` (`1,736+` registros de INEGI DENUE/SAIC/ENIGH, DataMéxico, MercadoLibre y MexConsumerPulse) para **Camila (2.º)** y **Valeria (4.º)**.
- **Base Privada de Largo Plazo:** `/opt/anahuac-six-agents/anahuac_six_agents_private.db` con archivo docente y purga de fin de semestre (Mayo 2027) únicamente bajo confirmación explícita (`CONFIRMAR-PURGA-202710`).

## Los Seis Agentes (Menús Desplegables 1 a 6)
1. **Camila** (Ideación · 2.º Sem.) — Réplica stock Tavus `Maya` (`r1ce7f5b22d4`) · INEGI/SQLite + Matriz D/F/V + Reto HMW + Minuta PDF.
2. **Valeria** (Ideación · 4.º Sem.) — Réplica stock Tavus `Anna - Professional` (`rf4e9d9790f0`) · INEGI/SQLite + Supuestos por Riesgo + D/F/V con Certeza + Minuta PDF.
3. **Diego** (Coaching · 2.º Sem.) — Réplica stock Tavus `Lucas - Studio` (`r3f4182ef554`) · Prototipo V0–V2 + Backlog Priorizado (máx. 3 *Debe*/semana) + Minuta PDF.
4. **Mateo** (Coaching · 4.º Sem.) — Réplica stock Tavus `Mateo` (`rbb3d627a705`, voz `v5afffb3826f5`) · Perfil vigente conservado intacto + Minuta PDF descargable.
5. **León** (Evaluador Fase 2 · 2.º Sem.) — Réplica stock Tavus `Daniel - Library` (`rc39f215e8cb`) · Evaluación doble pase MP4/ZIP/YouTube/Drive/OneDrive → Top 80 + Avatar en vivo.
6. **Alex** (Evaluadora Fase 2 · 4.º Sem.) — Réplica stock Tavus `Audrey` (`r8fbdfb197a8`) · Evaluación doble pase MP4/ZIP/YouTube/Drive/OneDrive → Top 80 + Avatar en vivo.
