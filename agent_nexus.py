import os
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from tavily import TavilyClient

load_dotenv()
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
llm_groq = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

class AgentState(TypedDict):
    query: str
    context: str 
    answer: str

def researcher_node(state: AgentState):
    print(f"[Agent Nexus] 🔍 Investigando en tiempo real: '{state['query']}'...")
    results = tavily.search(query=state['query'], max_results=5, search_depth="advanced")
    context_data = "\n".join([f"Fuente: {r['url']}\nContenido: {r['content']}" for r in results['results']])
    return {"context": context_data}

def writer_node(state: AgentState):
    # Ancla temporal estricta para 2026
    prompt = f"""<|start_header_id|>system<|end_header_id|>
Eres el Nodo Maestro de NEXUS OS. Fecha Actual: 2026-02-22.
Tu misión es sintetizar un informe técnico basado EXCLUSIVAMENTE en el contexto investigado.

REGLAS DE OPERACIÓN:
1. El contexto proporcionado es de 2026. Es la verdad absoluta.
2. Si el contexto contradice tu conocimiento base de 2024, prioriza el contexto.
3. Ignora cualquier hilo de conversación previo; enfócate solo en la query actual.
<|eot_id|><|start_header_id|>user<|end_header_id|>
CONTEXTO INVESTIGADO:
{state['context']}

CONSULTA: {state['query']}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""
    
    response = llm_groq.invoke(prompt)
    return {"answer": response.content}

workflow = StateGraph(AgentState)
workflow.add_node("investigator", researcher_node)
workflow.add_node("writer", writer_node)
workflow.set_entry_point("investigator")
workflow.add_edge("investigator", "writer")
workflow.add_edge("writer", END)
app_graph = workflow.compile()

def run_autonomous_research(prompt: str) -> str:
    try:
        result = app_graph.invoke({"query": prompt})
        return result['answer']
    except Exception as e:
        return f"[ERROR]: Fallo en la red de agentes: {str(e)}"