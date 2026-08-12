from __future__ import annotations

import math
import re

from API.core.lextrace_support.device import resolve_torch_device
from API.core.lextrace_support.cache import snapshot_download_cached_first


class BgeM3TextModel:
    model_name = "BAAI/bge-m3"
    embedding_dimension = 1024
    pooling_method = "cls"
    normalize_embeddings = True

    def __init__(
        self,
        *,
        revision: str,
        device: str = "cpu",
        batch_size: int = 4,
        cache_dir: str | None = None,
    ) -> None:
        if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
            raise ValueError("BGE-M3 Revision必须是40位提交哈希")
        self.revision = revision
        self.batch_size = batch_size
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:
            raise RuntimeError("BGE-M3依赖没有安装") from exc
        device = resolve_torch_device(device)
        local_path = snapshot_download_cached_first(
            repo_id=self.model_name,
            revision=revision,
            cache_dir=cache_dir,
            required_any=(
                "pytorch_model.bin",
                "model.safetensors",
                "pytorch_model-*.bin",
                "model-*.safetensors",
            ),
            # 推理只使用 PyTorch 权重和分词文件；跳过重复的 ONNX 权重、图片和说明文档。
            ignore_patterns=[
                "onnx/*",
                "imgs/*",
                "*.jpg",
                "*.webp",
                "README.md",
                ".gitattributes",
            ],
        )
        self.model = BGEM3FlagModel(
            local_path,
            normalize_embeddings=self.normalize_embeddings,
            use_fp16=device != "cpu",
            devices=device,
            pooling_method=self.pooling_method,
        )
        self.device = device
        self.tokenizer = self.model.tokenizer

    def token_count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def split_tokens(self, text: str, maximum: int, overlap: int) -> list[str]:
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        step = max(1, maximum - overlap)
        return [
            self.tokenizer.decode(
                tokens[index : index + maximum], skip_special_tokens=True
            )
            for index in range(0, len(tokens), step)
        ]

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        oversized = next(
            (index for index, text in enumerate(texts) if self.token_count(text) > 8192),
            None,
        )
        if oversized is not None:
            raise RuntimeError(f"BGE-M3输入超过8192 Token: index={oversized}")
        result = self.model.encode(
            texts,
            batch_size=self.batch_size,
            max_length=8192,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        rows = []
        for raw in result["dense_vecs"]:
            row = list(map(float, raw))
            norm = math.sqrt(sum(value * value for value in row))
            if (
                len(row) != self.embedding_dimension
                or not math.isfinite(norm)
                or norm == 0
            ):
                raise RuntimeError("BGE-M3返回了无效稠密向量")
            rows.append([value / norm for value in row])
        return rows


class DeterministicTextModel:
    """只用于单元测试，不允许装配到生产容器。"""

    model_name = "test/deterministic-1024"
    revision = "test-v1"
    embedding_dimension = 1024
    pooling_method = "deterministic"
    normalize_embeddings = True

    def token_count(self, text: str) -> int:
        return max(1, len(text))

    def split_tokens(self, text: str, maximum: int, overlap: int) -> list[str]:
        step = max(1, maximum - overlap)
        return [text[index : index + maximum] for index in range(0, len(text), step)]

    def embed(self, texts: list[str]) -> list[list[float]]:
        rows = []
        for text in texts:
            vector = [0.0] * 1024
            for index, char in enumerate(text.encode("utf-8")):
                vector[index % 1024] += (char + 1) / 256
            norm = sum(value * value for value in vector) ** 0.5 or 1.0
            rows.append([value / norm for value in vector])
        return rows


__all__ = ["BgeM3TextModel", "DeterministicTextModel"]
