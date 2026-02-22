import asyncio, threading, queue, re
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, Header
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, List, Optional

from router_core.circuit_breaker import UncertaintyCircuitBreaker
from inference_engine.logits_processor import EntropyExtractor, ForceEndLogitsProcessor
from inference_engine.custom_sampler import build_local_engine, LogitsProcessorList
from agent_nexus import run_autonomous_research

app = FastAPI(title="NEXUS OS - Semantic Gateway")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

MODEL_PATH = "D:/AI/modelos/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf" 
llm_engine = build_local_engine(MODEL_PATH)
executor = ThreadPoolExecutor(max_workers=4)
engine_lock = threading.Lock()
TARGET_TOKENS, HARD_LIMIT = 150, 200

SESSION_MEMORY: Dict[str, List[dict]] = {}

def get_short_term_memory(session_id: str, k_turns: int = 2) -> str:
    if session_id not in SESSION_MEMORY: SESSION_MEMORY[session_id] = []
    return "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in SESSION_MEMORY[session_id][-(k_turns * 2):]])

def rewrite_query(raw_prompt: str, history_text: str) -> str:
    """Resolución de correferencias con bypass de seguridad para evitar intoxicación."""
    if not history_text: return raw_prompt 
    
    # Bypass: Si no hay indicadores de referencia, no reescribir para mantener pureza semántica
    referential_patterns = r"\b(él|ella|eso|esa|ese|estos|aquello|ellos|lo|la|su|sus|referente a|al respecto)\b"
    if not re.search(referential_patterns, raw_prompt.lower()):
        return raw_prompt

    rewrite_prompt = f"""<|start_header_id|>system<|end_header_id|>
Eres un experto en resolución de correferencias. Sustituye pronombres por el sujeto del historial.
REGLA: Si la consulta es independiente, devuélvela EXACTAMENTE igual.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
Historial: {history_text} | Consulta: {raw_prompt}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>
{{"query_reescrita": \""""
    with engine_lock:
        res = llm_engine(rewrite_prompt, max_tokens=60, temperature=0.0, stop=["\"}"], echo=False)
    return res["choices"][0]["text"].strip().replace("\"", "") or raw_prompt

REFUSAL_TRIGGERS = ["no tengo acceso","información disponible hasta el 20 de octubre de 2022", "conocimiento limitado", "información en tiempo real", "corte de conocimiento" ,"fuente de datos en tiempo real","base de datos hasta el año 2022", ]

@app.post("/v1/chat/completions")
async def chat_completion_proxy(request: dict, x_session_id: Optional[str] = Header(default="default_session")):
    raw_prompt = request.get("prompt", "")
    extractor = EntropyExtractor()
    forced_eos = ForceEndLogitsProcessor(target_tokens=TARGET_TOKENS, window=30)
    processors = LogitsProcessorList([extractor, forced_eos])
    
    # Circuito de seguridad basado en entropía: Alpha controla la sensibilidad al ruido
    breaker = UncertaintyCircuitBreaker(alpha=0.3, t_base=2.5, beta=2.0, decay_lambda=0.05, k_consecutive=4)
    stream_queue, main_loop, abort_event = asyncio.Queue(), asyncio.get_running_loop(), threading.Event()

    def blocking_gen():
        clean_p = rewrite_query(raw_prompt, get_short_term_memory(x_session_id))
        SESSION_MEMORY[x_session_id].append({"role": "user", "content": clean_p})
        
        sys_prompt = f"""<|start_header_id|>system<|end_header_id|>
Eres NEXUS, un Arquitecto de IA. Responde de forma técnica y precisa.
REGLA DE ORO: Si necesitas datos de 2026 o acceso a red, di: "No tengo acceso a esa información".<|eot_id|>
<|start_header_id|>user<|end_header_id|>
{clean_p}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
"""
        with engine_lock:
            stream = llm_engine(sys_prompt, max_tokens=HARD_LIMIT, logits_processor=processors, stream=True)
            full_res = ""
            for chunk in stream:
                if abort_event.is_set(): break
                token = chunk["choices"][0]["text"]
                try: entropy = extractor.entropy_stream.get(timeout=0.4)
                except queue.Empty: entropy = 0.0
                asyncio.run_coroutine_threadsafe(stream_queue.put((token, entropy, clean_p)), main_loop)
                full_res += token

        if full_res and not abort_event.is_set():
            SESSION_MEMORY[x_session_id].append({"role": "assistant", "content": full_res})
        asyncio.run_coroutine_threadsafe(stream_queue.put((None, None, None)), main_loop)

    async def stream_generator():
        valid_ctx = ""
        while True:
            token, entropy, active_p = await stream_queue.get()
            if token is None: break
            
            # MATA LA ALUCINACIÓN: Si la entropía supera el umbral, abortamos e invocamos al Agente
            should_abort, _ = breaker.process_token(entropy)
            if should_abort:
                abort_event.set()
                yield "\n\n*[entropía crítica detectada - abortando inferencia local]*\n"
                yield f"\n[Agent Nexus]:\n{run_autonomous_research(active_p)}"; break 
            
            valid_ctx += token
            if len(valid_ctx) > 25 and any(t in valid_ctx.lower() for t in REFUSAL_TRIGGERS):
                abort_event.set()
                yield "\n\n*[escalando a modelo robusto]*\n"
                yield f"\n[Agent Nexus]:\n{run_autonomous_research(active_p)}"; break
            yield token

    main_loop.run_in_executor(executor, blocking_gen)
    return StreamingResponse(stream_generator(), media_type="text/plain")