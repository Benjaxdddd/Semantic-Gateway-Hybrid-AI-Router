import asyncio
import threading
import queue
import time
import json
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, Header
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, List, Optional

from router_core.circuit_breaker import UncertaintyCircuitBreaker
from inference_engine.logits_processor import EntropyExtractor
from inference_engine.custom_sampler import build_local_engine, LogitsProcessorList

# Importamos tu agente de rescate autónomo
from agent_nexus import run_autonomous_research

app = FastAPI(title="NEXUS OS - Semantic Gateway")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =================================================================
# 1. CARGA DEL MOTOR LOCAL Y CONCURRENCIA
# =================================================================
MODEL_PATH = "D:/AI/modelos/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf" 
llm_engine = build_local_engine(MODEL_PATH)
executor = ThreadPoolExecutor(max_workers=4)
engine_lock = threading.Lock()

# =================================================================
# 2. MEMORIA Y REESCRITURA (HACK ESTRUCTURAL BLINDADO)
# =================================================================
SESSION_MEMORY: Dict[str, List[dict]] = {}

def get_short_term_memory(session_id: str, k_turns: int = 3) -> str:
    if session_id not in SESSION_MEMORY:
        SESSION_MEMORY[session_id] = []
        return ""
    recent_history = SESSION_MEMORY[session_id][-(k_turns * 2):]
    if not recent_history:
        return ""
    return "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent_history])

def rewrite_query(raw_prompt: str, history_text: str) -> str:
    if not history_text:
        return raw_prompt 
        
    # [!!!] PROMPT BLINDADO: Obligamos a mantener la intención exacta
    rewrite_prompt = f"""<|start_header_id|>system<|end_header_id|>
Tu ÚNICA tarea es devolver un objeto JSON resolviendo los pronombres ("él", "esa") del historial. 
REGLA DE ORO: DEBES mantener la intención y las palabras exactas del usuario original. NO resumas ni cambies el sentido de la pregunta.
Ejemplo: {{"query_reescrita": "¿Cuál es el precio exacto de las acciones de Apple hoy?"}}
<|eot_id|><|start_header_id|>user<|end_header_id|>
Historial:
{history_text}

Mensaje actual: {raw_prompt}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
{{"query_reescrita": \""""

    with engine_lock:
        response = llm_engine(
            rewrite_prompt, 
            max_tokens=60, 
            temperature=0.0, 
            stop=["\"}"], 
            echo=False
        )
    
    generated_text = response["choices"][0]["text"].strip()
    rewritten = generated_text.replace("\"", "")
    
    return rewritten if rewritten else raw_prompt

# =================================================================
# 3. ESCALADO A LA NUBE (INTERCEPTOR SEMÁNTICO)
# =================================================================
REFUSAL_TRIGGERS = [
    "no tengo información", "no tengo acceso", "no puedo proporcionar", 
    "lo siento, pero no", "no conozco", "no dispongo", "no sé", "no me es posible"
]

def is_refusal(text_chunk: str) -> bool:
    text_lower = text_chunk.lower()
    return any(trigger in text_lower for trigger in REFUSAL_TRIGGERS)

def call_cloud_model_mock(prompt: str) -> str:
    """Escalado real a Agent Nexus (Groq 70B + Tavily)."""
    return run_autonomous_research(prompt)

# =================================================================
# 4. ORQUESTADOR PRINCIPAL (END-POINT)
# =================================================================
@app.post("/v1/chat/completions")
async def chat_completion_proxy(request: dict, x_session_id: Optional[str] = Header(default="default_session")):
    raw_prompt = request.get("prompt", "")
    
    extractor = EntropyExtractor()
    processors = LogitsProcessorList([extractor])
    breaker = UncertaintyCircuitBreaker(alpha=0.3, t_base=2.5, beta=2.0, decay_lambda=0.05, k_consecutive=4)
    
    stream_queue = asyncio.Queue()
    main_loop = asyncio.get_running_loop()
    abort_event = threading.Event()

    def blocking_generation():
        history_text = get_short_term_memory(x_session_id)
        clean_prompt = rewrite_query(raw_prompt, history_text)
        
        print(f"\n[Gateway] Sesión: {x_session_id}")
        if history_text:
            print(f"[Gateway] Prompt Original: '{raw_prompt}' -> Reescrito: '{clean_prompt}'")
        
        SESSION_MEMORY[x_session_id].append({"role": "user", "content": clean_prompt}) 
        
        formatted_prompt = f"<|start_header_id|>system<|end_header_id|>\nEres NEXUS, un Arquitecto de IA y asistente analítico riguroso. Tu objetivo es proporcionar información técnica precisa. Si no conoces un dato exacto, confiesa tu ignorancia inmediatamente; bajo ninguna circunstancia debes inventar cifras, nombres o hechos.<|eot_id|><|start_header_id|>user<|end_header_id|>\n{clean_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
        
        with engine_lock:
            stream = llm_engine(formatted_prompt, max_tokens=150, logits_processor=processors, stream=True)
            
            full_response = ""
            for chunk in stream:
                if abort_event.is_set():
                    break
                    
                token = chunk["choices"][0]["text"]
                
                try:
                    entropy = extractor.entropy_stream.get(timeout=0.5)
                except queue.Empty:
                    entropy = 0.0
                
                asyncio.run_coroutine_threadsafe(stream_queue.put((token, entropy, clean_prompt)), main_loop)
                full_response += token
                
        if full_response and not abort_event.is_set():
             SESSION_MEMORY[x_session_id].append({"role": "assistant", "content": full_response})
             
        asyncio.run_coroutine_threadsafe(stream_queue.put((None, None, None)), main_loop)

    async def stream_generator():
        valid_context = ""
        active_prompt = ""
        
        while True:
            token, entropy, clean_prompt = await stream_queue.get()
            if token is None:
                break
                
            active_prompt = clean_prompt
            
            should_abort, metrics = breaker.process_token(entropy)
            if should_abort:
                print(f"\n[!!!] ALUCINACIÓN DETECTADA en: '{token}' (Entropía EMA: {metrics['ema_entropy']:.2f})")
                abort_event.set()
                
                failure_zone = valid_context[-30:] + token
                yield "\n\n*[Incertidumbre detectada. Derivando a nodo LangGraph (RAG)...]*\n"
                
                # Simulador de RAG por ahora. Luego lo conectaremos a tu base vectorial.
                yield f"\n[Dato verificado]: Rescate ejecutado por alta entropía."
                break 
            
            valid_context += token
            
            if len(valid_context) > 15 and is_refusal(valid_context[-60:]):
                print(f"\n[>>>] RENDICIÓN DETECTADA. Escalando a Modelo B de la Nube.")
                abort_event.set()
                
                yield "\n\n*[Límite de capacidad local alcanzado. Escalando consulta a Agent Nexus (Groq 70B)...]*\n"
                
                cloud_response = call_cloud_model_mock(active_prompt)
                
                SESSION_MEMORY[x_session_id].append({"role": "assistant", "content": valid_context + "\n[Respuesta Cloud]: " + cloud_response})
                yield f"\n[Agent Nexus]:\n{cloud_response}"
                break
                
            yield token

    main_loop.run_in_executor(executor, blocking_generation)
    return StreamingResponse(stream_generator(), media_type="text/plain")