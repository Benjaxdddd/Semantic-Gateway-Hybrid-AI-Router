import os 
from dotenv import load_dotenv
from typing import TypedDict
from langgraph.graph import StateGraph, END

from langchain_groq import ChatGroq
from tavily import TavilyClient

load_dotenv()

if not os.getenv("TAVILY_API_KEY") or not os.getenv("GROQ_API_KEY"):
    raise ValueError("[Agent Nexus] Faltan las API KEYS en el archivo .env")

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
llm = ChatGroq(
    model="llama-3.3-70b-versatile", 
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

class AgentState(TypedDict):
    query: str
    context: str 
    answer: str

def researcher_node(state: AgentState):
    print(f"\n[Agent Nexus] 🔍 Investigando en la web: '{state['query']}'...")
    results = tavily.search(query=state['query'], max_results=3)
    context_data = "\n".join([r['content'] for r in results['results']])
    return {"context": context_data}

def writer_node(state: AgentState):
    print("[Agent Nexus] ✍️  Redactando informe con Llama-3.3-70B...")
    
    # [!!!] GUARDRAIL ESTRICTO: Previene alucinaciones si Tavily trae basura
    prompt = f"""
    Eres un analista experto. Usa el siguiente contexto web para responder a la pregunta.
    
    REGLA ESTRICTA: Si el contexto investigado no contiene la respuesta real a la pregunta, o si la pregunta es sobre el usuario físico o datos personales inaccesibles, DEBES responder textualmente: "No se encontraron datos verificables en la web sobre este tema." No inventes correlaciones ni asumas datos.
    
    PREGUNTA: {state['query']}
    
    CONTEXTO INVESTIGADO (Tavily Search):
    {state['context']}
    
    RESPUESTA FORMATO MARKDOWN:
    """
    
    response = llm.invoke(prompt)
    return {"answer": response.content}

workflow = StateGraph(AgentState)
workflow.add_node("investigator", researcher_node)
workflow.add_node("writer", writer_node)

workflow.set_entry_point("investigator") 
workflow.add_edge("investigator", "writer") 
workflow.add_edge("writer", END) 

app = workflow.compile()

def run_autonomous_research(prompt: str) -> str:
    try:
        result = app.invoke({"query": prompt})
        return result['answer']
    except Exception as e:
        print(f"[Agent Nexus] ❌ Error fatal: {e}")
        return f"El agente investigador falló: {str(e)}"

if __name__ == "__main__":
    pregunta = "¿De qué color es mi polera?"
    print(f"🚀 Iniciando Prueba Aislada: '{pregunta}'\n")
    print(run_autonomous_research(pregunta))