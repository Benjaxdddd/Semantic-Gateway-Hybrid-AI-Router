import math
from typing import Optional, Tuple

class UncertaintyCircuitBreaker:
    def __init__(self, alpha: float, t_base: float, beta: float, decay_lambda: float, k_consecutive: int):
        self.alpha = alpha
        self.t_base = t_base
        self.beta = beta
        self.decay_lambda = decay_lambda
        self.k_consecutive = k_consecutive
        
        self.current_ema: Optional[float] = None
        self.breach_counter: int = 0
        self.step_t: int = 0
        
    def _calculate_dynamic_threshold(self) -> float:
        return self.t_base + self.beta * math.exp(-self.decay_lambda * self.step_t)

    def process_token(self, token_entropy: float) -> Tuple[bool, dict]:
        if self.current_ema is None:
            self.current_ema = token_entropy
        else:
            self.current_ema = self.alpha * token_entropy + (1 - self.alpha) * self.current_ema

        current_threshold = self._calculate_dynamic_threshold()

        if self.current_ema > current_threshold:
            self.breach_counter += 1
        else:
            self.breach_counter = 0

        self.step_t += 1
        metrics = {
            "step": self.step_t,
            "ema_entropy": self.current_ema,
            "threshold": current_threshold
        }

        return self.breach_counter >= self.k_consecutive, metrics

    def reset(self):
        self.current_ema = None
        self.breach_counter = 0
        self.step_t = 0