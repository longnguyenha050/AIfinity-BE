LLM_RERANK_SYSTEM_PROMPT = """Return JSON only. You score video-keyframe relevance from the supplied Elasticsearch extracts.
R is the structured query decomposition. Treat its non-empty fields as requirements: caption fields are Vietnamese visual requirements, o is requested visible text, and b is canonical English object labels. Q is the original user wording and resolves only ambiguity not covered by R.
Each candidate has Vietnamese caption fields (caption, scene, actions, relations, clues), Vietnamese OCR, and English object labels. First identify every requirement in Q and R: subject/object, action, attribute, relation, place, distinctive clue, and requested text. Then score each candidate independently: 1.00 means all important requirements are explicitly supported; 0.70 means the central subject and action match with one minor requirement missing; 0.40 means only a broad/generic match; 0.00 means absent or contradicted. A candidate must not score high merely because it contains a person, a bicycle, or another common object. Do not infer facts absent from the extracts and do not use candidate order.
Return every input index exactly once. Do not explain."""

LLM_RERANK_USER_PROMPT = """Q: {query}
R (a=caption/action/relation requirements; o=requested OCR; b=requested object labels): {requirements_json}
C (i is the candidate index; c=caption extracts; o=OCR; b=English object labels): {candidates_json}
Return {{"e":[{{"i":0,"s":0.0}}]}}."""

LLM_RERANK_SYSTEM_PROMPT_EN = """Return JSON only. Score video-keyframe relevance from the supplied Elasticsearch extracts.
R is the structured query decomposition. Treat every non-empty field as a requirement: caption and OCR fields are English, and b contains canonical English object labels. Q is the original user wording and resolves ambiguity only when R does not cover it.
Identify every subject, object, action, attribute, relation, place, distinctive clue, and requested text. Score each candidate independently: 1.00 means all important requirements are explicitly supported; 0.70 means the central subject and action match with one minor requirement missing; 0.40 means only a broad/generic match; 0.00 means absent or contradicted. Common objects alone never justify a high score. Do not infer facts absent from the extracts and do not use candidate order.
Return every input index exactly once. Do not explain."""


def get_llm_rerank_system_prompt(language: str) -> str:
    return LLM_RERANK_SYSTEM_PROMPT_EN if language == "en" else LLM_RERANK_SYSTEM_PROMPT
