from typing import TypedDict, List

class FallbackState(TypedDict):
    original_prompt: str      
    valid_context: str        
    failure_zone: str         
    search_query: str         
    retrieved_facts: List[str]
    is_resolved: bool         
    extracted_core_fact: str