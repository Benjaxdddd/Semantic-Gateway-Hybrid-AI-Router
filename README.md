# NEXUS OS: Semantic Gateway & Hybrid AI Router

**NEXUS OS** es un orquestador de inferencia de vanguardia diseñado para maximizar la confiabilidad de los LLMs mediante una arquitectura híbrida de tres niveles. Implementa un **Enrutador Semántico** basado en métricas matemáticas de incertidumbre para mitigar alucinaciones en tiempo real.

## 🚀 Arquitectura del Sistema
El sistema opera bajo un flujo de decisión dinámico:
1. **Local Inference (Llama-3 8B):** Procesa consultas de baja complejidad localmente mediante `llama-cpp-python` para minimizar costos y latencia.
2. **Uncertainty Circuit Breaker:** Un interceptor matemático analiza la **Entropía EMA** de los logits durante el streaming. Si la incertidumbre supera el umbral crítico, el sistema decapita la generación.
3. **Agentic Fallback (LangGraph + Groq 70B):** Las consultas fallidas o de alta complejidad se escalan automáticamente a un grafo de agentes autónomos que realizan investigación web (Tavily) y validación NLI (DeBERTa).

## 🛠️ Stack Tecnológico
- **Inferencia Local:** Llama-3 8B (GGUF) optimizado para VRAM.
- **Orquestación:** FastAPI con Streaming asíncrono y concurrencia blindada.
- **Agentes:** LangGraph para la lógica de estados y recuperación de errores.
- **Validación:** DeBERTa-v3 para evaluación de Entailment/NLI.
- **Infraestructura:** Python 3.12, Windows/Linux con soporte CUDA.

## 📁 Estructura del Proyecto
```text
NEXUS_ROUTER/
├── agentic_fallback/    # Lógica de grafos y nodos de rescate
├── gateway/             # Servidor principal y proxy asíncrono
├── inference_engine/    # Motores de inferencia y extractores de logits
├── router_core/         # El corazón matemático: Circuit Breaker y Tuners
├── agent_nexus.py       # Agente autónomo de investigación web
└── index.html           # Interfaz de usuario reactiva (SSE)
