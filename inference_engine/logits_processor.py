import numpy as np
import queue
from llama_cpp import LogitsProcessor

class EntropyExtractor(LogitsProcessor):
    def __init__(self):
        self.entropy_stream = queue.Queue()

    def __call__(self, input_ids, scores):
        # Cálculo de Entropía de Shannon para detectar dispersión de logits
        probs = np.exp(scores) / np.sum(np.exp(scores))
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        self.entropy_stream.put(float(entropy))
        return scores

class ForceEndLogitsProcessor(LogitsProcessor):
    def __init__(self, target_tokens: int, window: int = 30, eos_token_id: int = 128009):
        self.target_tokens, self.window, self.eos_token_id = target_tokens, window, eos_token_id
        self.current_count = 0
        self.stop_tokens = [13, 30, 46, 198] 

    def __call__(self, input_ids, scores):
        self.current_count += 1
        if self.current_count > (self.target_tokens - self.window):
            progress = (self.current_count - (self.target_tokens - self.window)) / self.window
            bias = progress * 15.0 
            for t_id in self.stop_tokens:
                if t_id < len(scores): scores[t_id] += bias
            if self.eos_token_id < len(scores): scores[self.eos_token_id] += bias * 2 
        return scores