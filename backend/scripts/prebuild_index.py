"""Index the bundled sample documents at image-build time so cold starts are instant.

Run from the backend directory:  python -m scripts.prebuild_index
"""

from app.bootstrap import build_service
from app.config import get_settings

if __name__ == "__main__":
    service = build_service(get_settings(), with_llm=False)
    docs, chunks = service.stats()
    print(f"Index ready: {docs} documents, {chunks} chunks")
