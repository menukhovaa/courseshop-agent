"""Model configuration. Credentials exist only in process memory/env."""
import os
from dataclasses import dataclass, field
from urllib.parse import urlparse


@dataclass(frozen=True)
class ModelConfig:
    token: str = field(repr=False)
    base_url: str = "http://77.50.203.6/v1"
    model: str = "qwen3.6-27b"
    timeout: int = 120
    temperature: float = 0.1
    max_tokens: int = 1200

    def __post_init__(self):
        if not self.token or any(c.isspace() for c in self.token):
            raise ValueError("Missing or malformed course token")
        url = urlparse(self.base_url)
        if url.scheme not in {"http", "https"} or not url.netloc or url.username or url.password or url.query or url.fragment:
            raise ValueError("Invalid API base URL")

    @classmethod
    def from_env(cls):
        return cls(
            token=os.environ.get("COURSE_API_TOKEN", "").strip(),
            base_url=os.environ.get("COURSE_BASE_URL", "http://77.50.203.6/v1"),
            model=os.environ.get("COURSE_MODEL", "qwen3.6-27b"),
        )
