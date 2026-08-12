from __future__ import annotations

from pathlib import Path
from typing import Any


def snapshot_download_cached_first(
    *,
    required_any: tuple[str, ...] = (),
    **kwargs: Any,
) -> str:
    """优先复用完整本地快照，仅在缓存不存在时访问网络。"""

    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        local_path = snapshot_download(local_files_only=True, **kwargs)
        if not required_any or any(
            any(Path(local_path).glob(pattern)) for pattern in required_any
        ):
            return local_path
    except LocalEntryNotFoundError:
        pass
    return snapshot_download(local_files_only=False, **kwargs)


__all__ = ["snapshot_download_cached_first"]
