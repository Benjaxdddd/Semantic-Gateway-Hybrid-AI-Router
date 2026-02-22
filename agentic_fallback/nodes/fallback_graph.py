from langgraph.graph import StateGraph, END
from sentence_transformers import CrossEncoder
from agentic_fallback.state import FallbackState

# Cargado explícitamente en CPU (Offloading Estructural)
print("Cargando Evaluador NLI en CPU...")
nli_model = CrossEncoder('cross-encoder/nli-deberta-v3-small', device='cpu')

def query_formulator_node(state: FallbackState) -> FallbackState:
    failure = state["failure_zone"]
    # Simulación de formulación de búsqueda
    state["search_query"] = f"Buscar dato exacto para: {failure}"
    return state

def retrieval_node(state: FallbackState) -> FallbackState:
    # Simulación de búsqueda local
    state["retrieved_facts"] = ["El revenue reportado fue de 89 mil millones."]
    return state

def nli_evaluator_node(state: FallbackState) -> FallbackState:
    facts = " ".join(state["retrieved_facts"])
    scores = nli_model.predict([(facts, state["failure_zone"])])
    entailment_score = scores[0][1] 
    
    if entailment_score > 0.65:
        state["is_resolved"] = True
        state["extracted_core_fact"] = facts
    else:
        state["is_resolved"] = False
        state["extracted_core_fact"] = "Dato no disponible."
    return state

def build_graph():
    workflow = StateGraph(FallbackState)
    workflow.add_node("formulator", query_formulator_node)
    workflow.add_node("retrieval", retrieval_node)
    workflow.add_node("evaluator", nli_evaluator_node)
    
    workflow.set_entry_point("formulator")
    workflow.add_edge("formulator", "retrieval")
    workflow.add_edge("retrieval", "evaluator")
    
    def check_resolution(state: FallbackState):
        return "end" if state["is_resolved"] else "end"
            
    workflow.add_conditional_edges("evaluator", check_resolution, {"end": END})
    return workflow.compile()

# Instancia exportable
agentic_rescuer = build_graph()