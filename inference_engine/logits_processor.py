import numpy as np
import queue

class EntropyExtractor:
    """Extrae la Entropía de Shannon del tensor de logits sin bloquear el motor."""
    def __init__(self):
        self.entropy_stream = queue.Queue()

    def __call__(self, input_ids: list[int], logits: list[float]) -> list[float]:
        logits_array = np.array(logits)
        # Softmax estable
        exp_logits = np.exp(logits_array - np.max(logits_array))
        probs = exp_logits / np.sum(exp_logits)
        
        # H(X) = -sum( P(x) * log2(P(x)) )
        entropy = -np.sum(probs * np.log2(probs + 1e-9))
        self.entropy_stream.put(float(entropy))
        
        return logits