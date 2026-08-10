from app.domain.query import OOVEntity, ParsedQuery

COMMON_NOUNS = {
    "car",
    "woman",
    "man",
    "person",
    "dog",
    "cat",
    "bicycle",
    "bike",
    "shirt",
    "pants",
    "tree",
    "bus",
    "road",
    "street",
    "building",
    "house",
    "room",
    "table",
    "chair",
    "vehicle",
    "umbrella",
    "flower",
    "người",
    "xe",
    "ô tô",
    "xe đạp",
    "cây",
    "nhà",
    "ghế",
    "bàn",
    "áo",
    "quần",
}

FAMOUS_BRAND_LANDMARK_KEYWORDS = [
    "vinamilk",
    "samsung",
    "apple",
    "highlands",
    "starbucks",
    "nike",
    "adidas",
    "bến thành",
    "bítexco",
    "hoàn kiếm",
    "eiffel",
    "greta",
    "mickey",
    "coca",
]


class OOVDetector:
    """Out-of-Vocabulary (OOV) entity detector for landmark, logo, and brand entities."""

    async def detect(self, parsed_query: ParsedQuery) -> list[OOVEntity]:
        oov_entities: list[OOVEntity] = []

        # Check explicit entities extracted during parsing
        all_tokens = (
            parsed_query.entities + parsed_query.sub_queries + [parsed_query.raw_query]
        )

        for token in all_tokens:
            token_clean = token.strip().lower()
            if not token_clean or token_clean in COMMON_NOUNS:
                continue

            # Check if token matches brand, landmark or rare keyword
            is_oov = any(kw in token_clean for kw in FAMOUS_BRAND_LANDMARK_KEYWORDS)

            # If need_external_image flag was set by parser
            if is_oov or parsed_query.need_external_image:
                oov_entities.append(
                    OOVEntity(
                        name=token.strip(),
                        type="landmark_brand_or_character",
                        needs_external_visual_reference=True,
                    )
                )

        # Deduplicate by entity name
        seen = set()
        dedup_oov = []
        for item in oov_entities:
            if item.name.lower() not in seen:
                seen.add(item.name.lower())
                dedup_oov.append(item)

        return dedup_oov
