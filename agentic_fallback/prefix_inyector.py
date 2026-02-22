def format_prefix_forcing_prompt(original_prompt: str, retrieved_fact: str, valid_context: str) -> list:
    """
    Hack de KV Cache para engañar al modelo ensamblador obligándolo 
    a continuar el texto exacto sin romper el 'tone and voice'.
    """
    return [
        {"role": "system", "content": f"Usa el siguiente dato verificado para completar tu idea de forma fluida: {retrieved_fact}"},
        {"role": "user", "content": original_prompt},
        # El asistente 'cree' que ya escribió esto. NO debe haber espacio al final.
        {"role": "assistant", "content": valid_context} 
    ]