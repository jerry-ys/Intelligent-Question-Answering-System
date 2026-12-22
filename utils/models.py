from dataclasses import dataclass

@dataclass
class Context:
    user_id:str

@dataclass
class ResponseFormat:
    answer:str
    tool_used:str | None = None
    medical_references:str | None = None
    search_references:str | None = None
    confidence:float | None = None