# NEXUS OS: Semantic Gateway & Hybrid AI Router

NEXUS OS es un orquestador de inferencia de vanguardia diseñado para maximizar la confiabilidad de los LLMs mediante una arquitectura híbrida de tres niveles. Implementa un Enrutador Semántico basado en métricas matemáticas de incertidumbre para mitigar alucinaciones en tiempo real mediante el análisis de la entropía de los logits.

---

## 🚀 Arquitectura del Sistema

El sistema opera bajo un flujo de decisión dinámico y jerárquico:

1. **Local Inference (Llama-3 8B):** Procesa consultas de baja complejidad localmente mediante `llama-cpp-python` para minimizar costos y latencia operativa.
2. **Uncertainty Circuit Breaker:** Un interceptor matemático analiza la Entropía de Shannon de los logits durante el streaming. Si la incertidumbre supera el umbral crítico configurado, el sistema aborta la generación local.
3. **Agentic Fallback (LangGraph + Llama-3.3 70B):** Las consultas fallidas por entropía o que requieren datos de tiempo real se escalan automáticamente a un grafo de agentes autónomos que realizan investigación web avanzada vía Tavily API con anclaje temporal en 2026.

---

## 🛠️ Stack Tecnológico

* **Inferencia Local:** Llama-3 8B (GGUF Q4_K_M) optimizado para motores de logits personalizados.
* **Orquestación:** FastAPI con Streaming asíncrono y gestión de memoria de corto plazo con bypass de intoxicación semántica.
* **Agentes:** LangGraph para la lógica de estados, investigación y síntesis técnica de informes.
* **Logits Processing:** Extractor de entropía basado en Shannon para detección proactiva de alucinaciones.
* **Frontend:** Interfaz reactiva con Glassmorphism y renderizado dinámico de Markdown mediante Marked.js.

---

## 📁 Estructura del Proyecto
```text
NEXUS_ROUTER/
├── agentic_fallback/    # Lógica de grafos de LangGraph y nodos de rescate
├── gateway/             # Servidor FastAPI, Proxy asíncrono y Rewrite Query
├── inference_engine/    # Extractores de entropía y Force End Logits Processors
├── router_core/         # Lógica del Circuit Breaker y optimización de umbrales
├── agent_nexus.py       # Nodo maestro de investigación web y síntesis técnica
├── index.html           # Interfaz de usuario con soporte para tablas y Markdown
└── .env                 # Gestión blindada de credenciales (Groq/Tavily)
```

## 🧠 Mecanismo de Control: Entropía de Shannon

El núcleo preventivo del sistema utiliza el cálculo de entropía. Este valor mide la dispersión de la probabilidad de los tokens:

<div align="center" style="margin: 20px 0;">
  <img src="https://latex.codecogs.com/png.image?\dpi{150}\huge&space;H(x)=-\sum&space;p(i)\log&space;p(i)" alt="Fórmula de Entropía de Shannon: H(x) = suma negativa de p(i) log p(i)" />
</div>

Una **entropía alta** indica que el modelo local está "adivinando" el siguiente token con incertidumbre, lo que activa inmediatamente el escalamiento al modelo de 70B para garantizar la veracidad técnica y evitar alucinaciones.

---

<div align="center">

**Arquitecto:** Benjamin | **Versión:** 1.2.0 (Feb 2026)

</div>
