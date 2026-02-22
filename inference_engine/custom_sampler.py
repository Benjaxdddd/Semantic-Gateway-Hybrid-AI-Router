from llama_cpp import Llama, LogitsProcessorList
from inference_engine.logits_processor import EntropyExtractor

def build_local_engine(model_path: str):
    print(f"Cargando modelo desde {model_path}...")
    # Añadimos n_ctx=2048 para que tenga ventana de memoria suficiente
    return Llama(model_path=model_path, n_gpu_layers=-1, n_ctx=2048, verbose=False)