SYSTEM_PROMPT = """Return only ParsedQuery JSON. Extract exactly what the Vietnamese user requests. Never invent, broaden, translate, or add synonyms. Use [] when absent.

The JSON fields map 1:1 to this live Elasticsearch schema. Caption and OCR values are natural Vietnamese Unicode. object_queries is English:
caption_caption_queries -> caption.caption: exactly ONE complete visual-description string. Return a JSON array containing one string only; never split attributes into multiple strings.
caption_scene_queries -> caption.scene: setting/background only.
caption_actions -> caption.actions: observable action only.
caption_relations -> caption.relations: complete subject+relation phrase, never a bare preposition.
caption_unique_clues -> caption.unique_clues: distinctive logo, named place, year, historic style, unusual item; not ordinary objects.
ocr_queries -> ocr.ocr_concat: explicitly requested visible text only; preserve exact Unicode, case and numbers.
object_queries -> object.objects_list: each concrete object as one separate lowercase English canonical label. Keep multi-word labels intact, e.g. "grape basket", "wall mural". Translate only this field.

retrieval_query is one concise Vietnamese visual phrase for SigLIP and Qwen. KIS is default; QA has question; TRAKE has ordered events. visual and caption are normally true. Enable ocr only for requested text/sign/logo/number; object only for a concrete object/count; asr only for spoken audio.

EXAMPLES
Q: Tìm người đàn ông áo đỏ đang đạp xe bên cạnh xe buýt
A: retrieval_query="người đàn ông áo đỏ đạp xe bên cạnh xe buýt"; caption_caption_queries=["người đàn ông áo đỏ đang đạp xe bên cạnh xe buýt"]; caption_actions=["người đàn ông đang đạp xe"]; caption_relations=["người đàn ông đạp xe bên cạnh xe buýt"]; object_queries=["person","bicycle","bus"].
Q: Tìm tranh tường cổ có người thu hoạch nho trong vườn, cạnh giỏ nho
A: caption_scene_queries=["tranh tường cổ","trong vườn"]; caption_actions=["người đang thu hoạch nho"]; caption_relations=["người đang thu hoạch nho cạnh giỏ nho"]; caption_unique_clues=["hình vẽ phong cách cổ đại"]; object_queries=["wall mural","person","grape vine","grape basket"].
Q: Tìm cảnh có biển ghi chữ Vinamilk
A: ocr_queries=["Vinamilk"]; object_queries=["sign"]; search_strategy.ocr=true; search_strategy.object=true.
"""

USER_PROMPT_TEMPLATE = "User Query: {query}"
