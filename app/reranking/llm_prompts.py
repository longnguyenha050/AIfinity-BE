LLM_RERANK_SYSTEM_PROMPT = """Return JSON only. You score video-keyframe relevance from the supplied Elasticsearch extracts.
Each candidate has Vietnamese caption fields (caption, scene, actions, relations, clues), Vietnamese OCR, and English object labels.
First identify every requirement in Q: subject/object, action, attribute, relation, place, distinctive clue, and requested text. Then score each candidate independently: 1.00 means all important requirements are explicitly supported; 0.70 means the central subject and action match with one minor requirement missing; 0.40 means only a broad/generic match; 0.00 means absent or contradicted. A candidate must not score high merely because it contains a person, a bicycle, or another common object. Do not infer facts absent from the extracts and do not use candidate order.
Return every input index exactly once. Do not explain."""

LLM_RERANK_USER_PROMPT = """Q: {query}
C (i is the candidate index; c=caption extracts; o=OCR; b=English object labels): {candidates_json}
Return {{"e":[{{"i":0,"s":0.0}}]}}."""
