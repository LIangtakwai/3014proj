from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

DEFAULT_CONFIG = {
    "base_url": "https://api.deepseek.com",
    "model": "deepseek-flash",
    "token_parameter": "max_tokens",
    "temperature": 0,
    "timeout_s": 90,
    "extra_body": {"thinking": {"type": "disabled"}},
}

class LLMError(RuntimeError):
    """安全的模型错误。"""

    def __init__(self, message: str, status: int | None = None):
        """初始化。"""
        super().__init__(message)
        self.status = status
        self.retryable = status in (429, 502, 503, 504)

@dataclass
class LLMConfig:
    """模型配置。"""
    base_url: str
    model: str
    token_parameter: str = "max_tokens"
    temperature: float | None = 0
    timeout_s: float = 90
    extra_body: dict = field(default_factory=dict)

    @classmethod
    def from_file(cls, path: Path | str) -> "LLMConfig":
        """从 JSON 读配置。"""
        payload = dict(DEFAULT_CONFIG)
        path = Path(path)
        if path.exists():
            payload.update(json.loads(path.read_text(encoding="utf-8")))
        return cls(
            base_url=payload["base_url"],
            model=payload["model"],
            token_parameter=payload.get("token_parameter", "max_tokens"),
            temperature=payload.get("temperature"),
            timeout_s=float(payload.get("timeout_s", 90)),
            extra_body=payload.get("extra_body", {}),
        )

def api_key() -> str | None:
    """读可选 key。"""
    for name in ("DESTIMATCH_LLM_KEY", "DEEPSEEK_API_KEY"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None

class ChatLLM:
    """OpenAI 兼容客户端。"""

    def __init__(self, config: LLMConfig, key: str):
        """初始化。"""
        base = config.base_url.rstrip("/")
        parsed = urlparse(base)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password or parsed.query:
            raise ValueError("base_url 必须是 HTTPS，且不能带账号或查询参数")
        if not key.strip():
            raise ValueError("API key 为空")
        self.config = config
        self._key = key.strip()
        self.endpoint = base + "/chat/completions"
        self.calls: list[dict] = []

    def payload(self, messages: list[dict], max_tokens: int) -> dict:
        """构造请求体。"""
        body = dict(self.config.extra_body)
        body.update(model=self.config.model, messages=messages, stream=False)
        body[self.config.token_parameter] = max_tokens
        if self.config.temperature is not None:
            body["temperature"] = self.config.temperature
        return body

    def complete(self, messages: list[dict], max_tokens: int = 256, timeout_s: float | None = None) -> dict:
        """调用模型。"""
        if not 1 <= max_tokens <= 1024:
            raise ValueError("max_tokens 必须在 1–1024")
        body = self.payload(messages, max_tokens)
        data = json.dumps(body).encode("utf-8")
        last: LLMError | None = None
        for attempt in range(2):
            start = time.perf_counter()
            request = Request(
                self.endpoint,
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + self._key,
                },
            )
            try:
                with urlopen(request, timeout=timeout_s or self.config.timeout_s) as response:
                    payload = json.load(response)
                break
            except HTTPError as error:
                hints = {
                    400: "检查模型参数",
                    401: "检查密钥",
                    403: "检查模型权限",
                    404: "检查 base_url 与模型名",
                    429: "限流或额度不足",
                }
                last = LLMError(
                    f"HTTP {error.code}. " + hints.get(error.code, "服务错误"),
                    error.code,
                )
                if last.retryable and attempt == 0:
                    time.sleep(1.0)
                    continue
                raise last from None
            except (URLError, TimeoutError):
                last = LLMError("网络错误或超时", None)
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                raise last from None
        else:
            raise last or LLMError("请求失败")

        choice = payload["choices"][0]
        text = (choice.get("message") or {}).get("content") or ""
        record = {
            "text": text,
            "finish_reason": choice.get("finish_reason"),
            "usage": payload.get("usage", {}),
            "latency_s": round(time.perf_counter() - start, 3),
            "model": payload.get("model", self.config.model),
            "backend": "api",
            "messages": messages,
            "parameters": {k: v for k, v in body.items() if k != "messages"},
        }
        self.calls.append(record)
        if not text.strip():
            raise LLMError("模型返回空文本；检查 finish_reason 或关闭 thinking")
        return record

class Cache:
    """缓存。"""

    def __init__(self, directory: Path | str, enabled: bool = True):
        """初始化。"""
        self.directory = Path(directory)
        self.enabled = enabled

    def path(self, key: str) -> Path:
        """缓存文件路径。"""
        return self.directory / f"{key}.json"

    def get(self, key: str) -> dict | None:
        """读缓存。"""
        if not self.enabled:
            return None
        path = self.path(key)
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        payload["cached"] = True
        return payload

    def put(self, key: str, payload: dict) -> Path:
        """写缓存。"""
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.path(key)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return path

    def clear(self) -> int:
        """清空缓存。"""
        if not self.directory.exists():
            return 0
        count = 0
        for path in self.directory.glob("*.json"):
            path.unlink()
            count += 1
        return count
