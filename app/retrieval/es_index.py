import re
from typing import Any

from elastic_transport import HttpxAsyncHttpNode
from elasticsearch import AsyncElasticsearch

from app.core.config import settings
from app.core.logging import logger


class ElasticsearchIndex:
    """Elasticsearch index search and document lookup wrapper for keyframe text extracts."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        index_name: str | None = None,
        cf_client_id: str | None = None,
        cf_client_secret: str | None = None,
        username: str | None = None,
        password: str | None = None,
        es_client: AsyncElasticsearch | None = None,
    ):
        self.url = (url or settings.ELASTICSEARCH_URL or "").rstrip("/")
        self.api_key = api_key or settings.ELASTICSEARCH_API_KEY
        self.username = username or settings.ELASTICSEARCH_USERNAME
        self.password = password or settings.ELASTICSEARCH_PASSWORD
        self.index_name = index_name or settings.ELASTICSEARCH_INDEX or "extracts"
        self.cf_client_id = cf_client_id or settings.CF_ACCESS_CLIENT_ID
        self.cf_client_secret = cf_client_secret or settings.CF_ACCESS_CLIENT_SECRET
        if es_client is not None:
            self._client = es_client
            self._owned_client = False
        else:
            self._client = self._create_client()
            self._owned_client = True

    def _create_client(self) -> AsyncElasticsearch:
        headers: dict[str, str] = {}
        if self.cf_client_id:
            headers["CF-Access-Client-Id"] = self.cf_client_id
        if self.cf_client_secret:
            headers["CF-Access-Client-Secret"] = self.cf_client_secret

        client_kwargs: dict[str, Any] = {
            "hosts": [self.url] if self.url else ["http://localhost:9200"],
            "headers": headers if headers else None,
            "request_timeout": settings.ES_REQUEST_TIMEOUT_SECONDS,
            "max_retries": settings.ES_TRANSIENT_RETRIES,
            "retry_on_timeout": True,
            "retry_on_status": (429, 502, 503, 504),
            "node_class": HttpxAsyncHttpNode,
        }
        if self.api_key:
            client_kwargs["api_key"] = self.api_key
        elif self.username and self.password:
            client_kwargs["basic_auth"] = (self.username, self.password)

        return AsyncElasticsearch(**client_kwargs)

    async def close(self) -> None:
        if self._owned_client and self._client:
            await self._client.close()

    @staticmethod
    def _response_body(response: Any) -> dict[str, Any]:
        """Normalize official ES responses and lightweight test doubles."""
        body = getattr(response, "body", response)
        if isinstance(body, dict):
            return body
        return dict(body)

    @staticmethod
    def _with_video_filter(
        query: dict[str, Any], video_id: str | None
    ) -> dict[str, Any]:
        """Wrap an ES query so it only matches keyframes of the given video."""
        if not video_id:
            return query
        return {
            "bool": {
                "must": [
                    {"term": {"video_id": video_id}},
                    query,
                ]
            }
        }

    async def search_text(
        self,
        query_text: str,
        fields: list[str],
        top_k: int = 100,
        video_id: str | None = None,
    ) -> list[dict]:
        """Search keyframe documents in Elasticsearch by query text on target fields.

        When ``video_id`` is given, only that video's keyframes are matched
        (video-scoped deep retrieval).
        """
        if not query_text or not query_text.strip():
            return []

        if len(fields) == 1:
            query = {
                "match": {
                    fields[0]: {
                        "query": query_text,
                        "fuzziness": "AUTO",
                    }
                }
            }
        else:
            query = {
                "multi_match": {
                    "query": query_text,
                    "fields": fields,
                    "fuzziness": "AUTO",
                }
            }
        query_body = {
            "query": self._with_video_filter(query, video_id),
            "size": top_k,
        }

        try:
            resp = await self._client.search(
                index=self.index_name,
                body=query_body,
            )
            return self._parse_hits(self._response_body(resp))
        except Exception as e:
            logger.error(f"Elasticsearch search failed on index {self.index_name}: {e}")
            raise

    async def search_asr_chunks(
        self,
        query_text: str,
        top_k: int = 100,
        index_name: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search transcript chunks from the dedicated ASR index."""
        if not query_text.strip():
            return []
        response = await self._client.search(
            index=index_name or settings.ASR_ELASTICSEARCH_INDEX,
            body={
                "query": {"match": {"text": {"query": query_text, "fuzziness": "AUTO"}}},
                "size": top_k,
            },
        )
        hits = self._response_body(response).get("hits", {}).get("hits", [])
        return [
            {
                **dict(hit.get("_source", {})),
                "asr_point_id": str(hit.get("_id") or hit.get("_source", {}).get("point_id") or ""),
                "asr_score": float(hit.get("_score") or 0.0),
            }
            for hit in hits
            if hit.get("_source", {}).get("video_id")
        ]

    async def resolve_asr_chunks_to_keyframes(
        self, chunks: list[dict[str, Any]]
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Resolve every ASR chunk to the nearest real keyframe in its video."""
        if not chunks:
            return []

        searches: list[dict[str, Any]] = []
        for chunk in chunks:
            video_id = str(chunk["video_id"])
            video_ids = [video_id]
            split_match = re.match(r"^L26([a-e])_V(\d{3})$", video_id, re.IGNORECASE)
            canonical_match = re.match(r"^L26_V(\d{3})$", video_id, re.IGNORECASE)
            if split_match:
                video_ids.append(f"L26_V{split_match.group(2)}")
            elif canonical_match:
                number = int(canonical_match.group(1))
                if 1 <= number <= 499:
                    split = "abcde"[min(number // 100, 4)]
                    video_ids.append(f"L26{split}_V{canonical_match.group(1)}")
            start_seconds = float(chunk.get("start_ms") or 0) / 1000.0
            end_seconds = float(chunk.get("end_ms") or chunk.get("start_ms") or 0) / 1000.0
            target = (start_seconds + end_seconds) / 2.0
            searches.extend((
                {"index": self.index_name},
                {
                    "query": {"bool": {"filter": [{"terms": {"video_id": video_ids}}]}},
                    "size": 1,
                    "sort": [
                        {
                            "_script": {
                                "type": "number",
                                "order": "asc",
                                "script": {
                                    "lang": "painless",
                                    "source": "doc['pts_time'].size() == 0 ? Double.MAX_VALUE : Math.abs(doc['pts_time'].value - params.target)",
                                    "params": {"target": target},
                                },
                            }
                        }
                    ],
                },
            ))

        response = await self._client.msearch(searches=searches)
        resolved: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for chunk, item in zip(chunks, self._response_body(response).get("responses", [])):
            hits = item.get("hits", {}).get("hits", [])
            if hits:
                resolved.append((chunk, dict(hits[0].get("_source", {}))))
        return resolved

    async def msearch_text(
        self,
        searches: list[tuple[str, list[str], int]],
        video_id: str | None = None,
    ) -> list[dict]:
        """Run independent text searches in one Elasticsearch ``_msearch`` round-trip.

        The result order is identical to ``searches``. Individual response
        errors are preserved so callers can keep a failed evidence pool from
        aborting the other pools.  When ``video_id`` is given, every search in
        the batch is restricted to that video.
        """
        if not searches:
            return []

        request_parts: list[dict[str, Any]] = []
        for query_text, fields, top_k in searches:
            query: dict[str, Any]
            if len(fields) == 1:
                query = {
                    "match": {fields[0]: {"query": query_text, "fuzziness": "AUTO"}}
                }
            else:
                query = {
                    "multi_match": {
                        "query": query_text,
                        "fields": fields,
                        "fuzziness": "AUTO",
                    }
                }
            request_parts.extend(
                (
                    {},
                    {
                        "query": self._with_video_filter(query, video_id),
                        "size": top_k,
                    },
                )
            )

        try:
            response = await self._client.msearch(
                index=self.index_name, searches=request_parts
            )
            results: list[dict] = []
            for item in self._response_body(response).get("responses", []):
                if "error" in item:
                    results.append({"error": item["error"]})
                else:
                    results.append(
                        {"hits": self._parse_hits(item), "took": item.get("took")}
                    )
            return results
        except Exception as exc:
            logger.error(
                "Elasticsearch msearch failed on index %s: %s", self.index_name, exc
            )
            raise

    async def search_terms(
        self,
        terms: list[str],
        field: str,
        top_k: int = 100,
        video_id: str | None = None,
    ) -> list[dict]:
        """Search keyword[] fields using terms query (exact match for keyword-typed fields).

        When ``video_id`` is given, only that video's keyframes are matched
        (video-scoped deep retrieval).
        """
        if not terms:
            return []

        query_body = {
            "query": self._with_video_filter({"terms": {field: terms}}, video_id),
            "size": top_k,
        }

        try:
            resp = await self._client.search(
                index=self.index_name,
                body=query_body,
            )
            return self._parse_hits(self._response_body(resp))
        except Exception as e:
            logger.error(
                f"Elasticsearch terms search failed on index {self.index_name}: {e}"
            )
            raise

    async def get_keyframe(self, video_id: str, frame_id: int) -> dict | None:
        """Fetch one keyframe's raw metadata by its exact identifiers."""
        query_body = {
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"video_id": video_id}},
                        {"term": {"frame_id": frame_id}},
                    ]
                }
            },
            "size": 1,
        }
        response = await self._client.search(index=self.index_name, body=query_body)
        hits = self._response_body(response).get("hits", {}).get("hits", [])
        if not hits:
            return None
        source = dict(hits[0].get("_source", {}))
        source.setdefault("video_id", video_id)
        source.setdefault("frame_id", frame_id)
        return source

    async def get_video_metadata(self, video_id: str) -> dict | None:
        """Fetch video-level fields used when an inspection frame is absent."""
        query_body = {
            "query": {"term": {"video_id": video_id}},
            "size": 1,
            "_source": ["video_id", "watch_url", "folder_id"],
        }
        response = await self._client.search(index=self.index_name, body=query_body)
        hits = self._response_body(response).get("hits", {}).get("hits", [])
        return dict(hits[0].get("_source", {})) if hits else None

    async def get_library_batches(self) -> list[dict]:
        """Return only L** buckets; no frame documents are transferred."""
        body = {
            "size": 0,
            "aggs": {
                "batches": {
                    "terms": {"field": "folder_id", "size": 200, "order": {"_key": "asc"}},
                    "aggs": {"videos": {"cardinality": {"field": "video_id"}}},
                }
            },
        }
        response = await self._client.search(index=self.index_name, body=body)
        buckets = self._response_body(response).get("aggregations", {}).get("batches", {}).get("buckets", [])
        return [
            {"batch_id": str(bucket["key"]), "frame_count": int(bucket["doc_count"]), "video_count": int(bucket.get("videos", {}).get("value", 0))}
            for bucket in buckets
        ]

    async def get_library_videos(self, batch_id: str) -> list[dict]:
        """Return V** buckets for one selected L** batch."""
        body = {
            "size": 0,
            "query": {"term": {"folder_id": batch_id}},
            "aggs": {"videos": {"terms": {"field": "video_id", "size": 2000, "order": {"_key": "asc"}}}},
        }
        response = await self._client.search(index=self.index_name, body=body)
        buckets = self._response_body(response).get("aggregations", {}).get("videos", {}).get("buckets", [])
        return [{"video_id": str(bucket["key"]), "frame_count": int(bucket["doc_count"])} for bucket in buckets]

    async def get_library_frame_page(
        self, video_id: str, page: int, page_size: int
    ) -> tuple[int, list[dict]]:
        """Fetch one real ES page, including complete frame metadata."""
        response = await self._client.search(
            index=self.index_name,
            body={
                "query": {"term": {"video_id": video_id}},
                "from": (page - 1) * page_size,
                "size": page_size,
                "sort": [{"frame_id": "asc"}],
                "track_total_hits": True,
            },
        )
        body = self._response_body(response)
        total_value = body.get("hits", {}).get("total", 0)
        total = int(total_value.get("value", 0) if isinstance(total_value, dict) else total_value)
        frames = [dict(hit.get("_source", {})) for hit in body.get("hits", {}).get("hits", [])]
        return total, frames

    def _parse_hits(self, resp: dict) -> list[dict]:
        """Shared hit parser: normalizes ES hits to flat match dicts with nested extract objects preserved."""
        raw_hits = resp.get("hits", {}).get("hits", [])
        valid_matches: list[dict] = []
        rank = 1

        for hit in raw_hits:
            source = hit.get("_source", {})
            doc_id = hit.get("_id")
            video_id = source.get("video_id")
            raw_frame_id = source.get("frame_id")

            if not video_id or raw_frame_id is None:
                logger.warning(f"Skipping ES hit {doc_id} missing video_id or frame_id")
                continue

            try:
                frame_id = int(raw_frame_id)
            except (ValueError, TypeError):
                logger.warning(
                    f"Skipping ES hit {doc_id} invalid frame_id: {raw_frame_id}"
                )
                continue

            full_keyframe_id = (
                source.get("full_keyframe_id") or f"{video_id}_{frame_id}"
            )

            # Preserve nested objects as-is from live schema (caption={...}, object={...}, ocr={...})
            match_data = {
                "_id": str(doc_id) if doc_id is not None else None,
                "point_id": str(doc_id) if doc_id is not None else None,
                "video_id": str(video_id),
                "frame_id": frame_id,
                "keyframe_id": full_keyframe_id,
                "full_keyframe_id": full_keyframe_id,
                "timestamp": source.get("pts_time"),
                "watch_url": source.get("watch_url"),
                "keyframe_index": source.get("keyframe_index"),
                "relative_keyframe_path": source.get("relative_keyframe_path"),
                "image_path": source.get("relative_keyframe_path"),
                "score": float(hit.get("_score") or 0.0),
                "rank": rank,
                "folder_id": source.get("folder_id"),
                "keyframe_filename": source.get("keyframe_filename"),
                "caption": source.get("caption"),  # nested object or None
                "object": source.get("object"),  # nested object or None
                "ocr": source.get("ocr"),  # nested object or None
            }
            valid_matches.append(match_data)
            rank += 1

        return valid_matches

    async def mget_extracts(self, doc_ids: list[str]) -> dict[str, dict]:
        """Fetch documents by document IDs to enrich candidate metadata with text extracts."""
        valid_ids = [str(d) for d in doc_ids if d]
        if not valid_ids:
            return {}

        try:
            resp = await self._client.mget(
                index=self.index_name,
                body={"ids": valid_ids},
            )
            docs = resp.get("docs", [])
            extracted_map: dict[str, dict] = {}

            for d in docs:
                if d.get("found"):
                    doc_id = str(d.get("_id"))
                    source = d.get("_source", {})
                    # Preserve nested objects as-is from live schema
                    extracted_map[doc_id] = {
                        "caption": source.get("caption"),
                        "object": source.get("object"),
                        "ocr": source.get("ocr"),
                        "full_keyframe_id": source.get("full_keyframe_id"),
                    }

            return extracted_map

        except Exception as e:  # noqa: BLE001 - external client compatibility boundary
            logger.warning(f"Elasticsearch mget lookup failed: {e}")
            return {}

    async def check_health(self) -> dict:
        """Check connection status of Elasticsearch cluster."""
        if not self.url:
            return {"status": "unconfigured", "detail": "ELASTICSEARCH_URL is not set"}
        try:
            await self._client.count(index=self.index_name)
            return {
                "status": "healthy",
                "index": self.index_name,
                "connected": True,
            }
        except Exception as e:  # noqa: BLE001 - health endpoint must stay responsive
            return {"status": "unhealthy", "detail": str(e)}
