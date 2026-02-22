import optuna
import numpy as np
import math

# =====================================================================
# 1. EL SIMULADOR DEL CIRCUIT BREAKER (Copia exacta de tu lógica en vivo)
# =====================================================================
def simulate_circuit_breaker(entropy_series, alpha, t_base, beta, decay_lambda, k_consecutive):
    """
    Simula el paso del tiempo sobre una matriz de entropías estáticas.
    Retorna True si el sistema habría cortado la conexión, False si la dejó pasar.
    """
    current_ema = None
    breach_counter = 0
    
    for step_t, token_entropy in enumerate(entropy_series):
        # 1. Actualizar EMA
        if current_ema is None:
            current_ema = token_entropy
        else:
            current_ema = alpha * token_entropy + (1 - alpha) * current_ema
            
        # 2. Calcular umbral en este instante t
        current_threshold = t_base + beta * math.exp(-decay_lambda * step_t)
        
        # 3. Evaluar
        if current_ema > current_threshold:
            breach_counter += 1
            if breach_counter >= k_consecutive:
                return True # ¡El enrutador cortó la conexión!
        else:
            breach_counter = 0 # El modelo se recuperó
            
    return False # Terminó la secuencia sin disparar la alarma

# =====================================================================
# 2. LA FUNCIÓN OBJETIVO DE OPTUNA (La mirada del Arquitecto)
# =====================================================================
def objective(trial, dataset):
    """
    Busca los hiperparámetros que minimicen el costo financiero y de reputación.
    """
    # El espacio de búsqueda (Tweak esto según cómo se comporte tu Llama-3 DPO)
    alpha = trial.suggest_float("alpha", 0.1, 0.9)
    t_base = trial.suggest_float("t_base", 0.1, 2.0)
    beta = trial.suggest_float("beta", 0.5, 3.0)
    decay_lambda = trial.suggest_float("decay_lambda", 0.01, 0.2)
    k_consecutive = trial.suggest_int("k_consecutive", 2, 6)
    
    # Asimetría de negocio
    COST_FALSE_POSITIVE = 10   # Costo de derivar a LangGraph sin necesidad
    COST_FALSE_NEGATIVE = 100  # Costo de dejar pasar una mentira al usuario
    
    total_cost = 0
    
    for entropy_series, is_hallucination in dataset:
        router_triggered = simulate_circuit_breaker(
            entropy_series, alpha, t_base, beta, decay_lambda, k_consecutive
        )
        
        if router_triggered and not is_hallucination:
            # Falso Positivo
            total_cost += COST_FALSE_POSITIVE
        elif not router_triggered and is_hallucination:
            # Falso Negativo
            total_cost += COST_FALSE_NEGATIVE
            
    return total_cost

# =====================================================================
# 3. ENTORNO DE PRUEBAS AUTOMÁTICO (Mocking para que corras esto hoy)
# =====================================================================
def generate_mock_dataset(num_samples=100):
    """
    Genera firmas de entropía falsas. 
    En producción, DEBES reemplazar esto con los logs reales de tu Gateway.
    """
    print("Generando dataset sintético de calibración...")
    dataset = []
    for _ in range(num_samples):
        # 70% tráfico seguro, 30% alucinaciones complejas
        is_hallucination = np.random.rand() > 0.7 
        length = np.random.randint(20, 80)
        
        # Un modelo seguro suele tener entropía base ruidosa al inicio, que luego cae
        base_entropy = np.random.exponential(0.5, size=length) + 0.1
        
        if is_hallucination:
            # Simulamos un pico de entropía sostenido hacia la mitad de la respuesta
            start_panic = np.random.randint(10, length - 5)
            base_entropy[start_panic:start_panic+6] += np.random.uniform(1.5, 3.0, size=6)
            
        dataset.append((base_entropy, is_hallucination))
        
    return dataset

if __name__ == "__main__":
    print("=== Nexus Router: Optimizador de Incertidumbre ===")
    
    # 1. Cargar datos (Sintéticos por ahora)
    mock_data = generate_mock_dataset(200)
    
    # 2. Configurar Optuna para silenciar su salida excesiva y enfocarse en el resultado
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    
    print("Iniciando simulación Bayesiana (2000 trials)...")
    # Usamos una lambda para pasarle el dataset a la función objetivo
    study.optimize(lambda trial: objective(trial, mock_data), n_trials=2000, show_progress_bar=True)
    
    print("\n[+] Calibración Completada [+]")
    print(f"Mejor Score (Costo Mínimo): {study.best_value}")
    print("Copia estos parámetros en tu gateway/main_proxy.py:")
    for key, value in study.best_params.items():
        if isinstance(value, float):
            print(f"    {key}={value:.4f},")
        else:
            print(f"    {key}={value},")