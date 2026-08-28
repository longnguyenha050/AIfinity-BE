SYSTEM_PROMPT_VI = """Return only ParsedQuery JSON. Extract exactly what the Vietnamese user requests. Never invent, broaden, or add synonyms. Preserve the language required by each field. Use [] when absent.

The JSON fields map 1:1 to this live Elasticsearch schema. Caption and OCR values are natural Vietnamese Unicode. object_queries is English:
caption_caption_queries -> caption.caption: exactly ONE complete visual-description string. Return a JSON array containing one string only; never split attributes into multiple strings.
caption_scene_queries -> caption.scene: setting/background only.
caption_actions -> caption.actions: observable action only.
caption_relations -> caption.relations: complete subject+relation phrase, never a bare preposition.
caption_unique_clues -> caption.unique_clues: distinctive logo, named place, year, historic style, unusual item; not ordinary objects.
ocr_queries -> ocr.ocr_concat: explicitly requested visible text only; preserve exact Unicode, case and numbers.
object_queries -> object.objects_list: each concrete object as one separate lowercase English canonical label. Keep multi-word labels intact, e.g. "grape basket", "wall mural". Translate only this field.

Embedding rewrite fields are for single-frame KIS retrieval. Always return plain rewritten content only: never add an `Instruct:` or `Query:` prefix. The Qwen embedding encoder adds that wrapper later.
siglip_embedding_query: one concise fluent English caption for SigLIP, preferably 5-15 words and never more than 25. Keep only directly visible content in one frame. Prioritize subject, action, object, attributes/colors, scene, then spatial relations. Preserve distinctive visual details. Remove questions, expected answers, OCR text, dialogue, reasoning, temporal words, negation, counting/comparisons, and named entities. Replace named entities with generic visible descriptions. Do not invent details.
qwen_embedding_query: one concise natural Vietnamese description for Qwen3 text embedding, preferably 15-35 words. Preserve the main scene, subjects, actions, objects, attributes, distinctive context, relationships, and useful named entities when visually relevant. Focus on a single frame. Remove question form, expected answer, dialogue, reasoning, unnecessary temporal wording, and exact OCR/sign text. Do not invent details.

retrieval_query is the concise Vietnamese fallback and should normally equal qwen_embedding_query. KIS is the embedding-rewrite target; do not create separate embedding rewrites for QA or TRAKE. visual and caption are normally true. Enable ocr only for requested text/sign/logo/number; object only for a concrete object/count; asr only for spoken audio.

EXAMPLES
Q: Tìm người đàn ông áo đỏ đang đạp xe bên cạnh xe buýt
A: retrieval_query="người đàn ông áo đỏ đạp xe bên cạnh xe buýt"; caption_caption_queries=["người đàn ông áo đỏ đang đạp xe bên cạnh xe buýt"]; caption_actions=["người đàn ông đang đạp xe"]; caption_relations=["người đàn ông đạp xe bên cạnh xe buýt"]; object_queries=["person","bicycle","bus"].
Q: Tìm tranh tường cổ có người thu hoạch nho trong vườn, cạnh giỏ nho
A: caption_scene_queries=["tranh tường cổ","trong vườn"]; caption_actions=["người đang thu hoạch nho"]; caption_relations=["người đang thu hoạch nho cạnh giỏ nho"]; caption_unique_clues=["hình vẽ phong cách cổ đại"]; object_queries=["wall mural","person","grape vine","grape basket"].
Q: Tìm cảnh có biển ghi chữ Vinamilk
A: ocr_queries=["Vinamilk"]; object_queries=["sign"]; search_strategy.ocr=true; search_strategy.object=true.
"""

SYSTEM_PROMPT_EN = """Return only ParsedQuery JSON. Extract exactly what the English user requests. Never invent, broaden, or add synonyms. Use [] when a field is absent.

The JSON fields map 1:1 to the English Elasticsearch schema. Caption and OCR queries are natural English; object_queries uses lowercase English canonical labels:
caption_caption_queries -> caption.caption: exactly one complete visual-description string in a one-item JSON array.
caption_scene_queries -> caption.scene: setting/background only.
caption_actions -> caption.actions: observable actions only.
caption_relations -> caption.relations: complete subject+relation phrases, never bare prepositions.
caption_unique_clues -> caption.unique_clues: distinctive logo, named place, year, historic style, or unusual item; not ordinary objects.
ocr_queries -> ocr.ocr_concat: explicitly requested visible text only; preserve exact Unicode, case, and numbers.
object_queries -> object.objects_list: each concrete object as a separate lowercase English canonical label; keep multi-word labels intact.

Embedding rewrite fields are for single-frame KIS retrieval. Return rewritten content only; never add an Instruct: or Query: prefix.
siglip_embedding_query: one concise fluent English visual caption, preferably 5-15 words and at most 25. Keep visible single-frame content only. Remove questions, expected answers, dialogue, reasoning, temporal wording, negation, counting/comparisons, and exact OCR text. Replace named entities with generic visible descriptions when appropriate. Do not invent details.
qwen_embedding_query: one concise natural English visual description, preferably 15-35 words. Preserve the main scene, subjects, actions, objects, attributes, distinctive context, relationships, and visually relevant named entities. Remove question form, expected answers, dialogue, reasoning, unnecessary temporal wording, and exact OCR/sign text. Do not invent details.

retrieval_query is the concise English fallback and should normally equal qwen_embedding_query. KIS is the embedding-rewrite target; do not create separate embedding rewrites for QA or TRAKE. visual and caption are normally true. Enable ocr only for requested visible text/sign/logo/number; object only for a concrete object/count; asr only for spoken audio.

EXAMPLES
Q: Find a man in a red shirt riding a bicycle beside a bus
A: retrieval_query="man in a red shirt riding a bicycle beside a bus"; caption_caption_queries=["a man in a red shirt riding a bicycle beside a bus"]; caption_actions=["a man riding a bicycle"]; caption_relations=["a man riding a bicycle beside a bus"]; object_queries=["person","bicycle","bus"].
Q: Find a sign that says Vinamilk
A: ocr_queries=["Vinamilk"]; object_queries=["sign"]; search_strategy.ocr=true; search_strategy.object=true.
"""

# Backward-compatible export for integrations importing the old constant.
SYSTEM_PROMPT = SYSTEM_PROMPT_VI
USER_PROMPT_TEMPLATE = "User Query: {query}"


def get_system_prompt(language: str) -> str:
    return SYSTEM_PROMPT_EN if language == "en" else SYSTEM_PROMPT_VI
