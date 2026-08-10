import hashlib


class BaseCache:
    """Async cache interface using SHA-256 key hashing."""

    def __init__(self, default_ttl: int = 3600):
        self.default_ttl = default_ttl
        self._store: dict[str, str] = {}

    def compute_key(self, prefix: str, payload: str) -> str:
        raw = f"{prefix}:{payload.strip().lower()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def get(self, key: str) -> str | None:
        return self._store.get(key)

    async def set(self, key: str, value: str, ttl: int | None = None) -> None:
        self._store[key] = value
