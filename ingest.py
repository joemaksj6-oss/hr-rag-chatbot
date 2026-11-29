#!/usr/bin/env python3
"""Index HR policy documents into OpenSearch.

  python ingest.py                       # index ./data
  python ingest.py --docs my_policies    # index another folder or file
  python ingest.py --recreate            # drop and rebuild the indexes first
"""

import argparse
import sys

from hr_chatbot.config import Config
from hr_chatbot.embeddings import EmbeddingError
from hr_chatbot.factory import make_embedder, make_store
from hr_chatbot.ingest import ingest
from hr_chatbot.stores.opensearch_store import OpenSearchError


def main() -> int:
    cfg = Config.from_env()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--docs", default=cfg.docs_path, help="file or folder (default: %(default)s)")
    parser.add_argument("--recreate", action="store_true", help="delete and rebuild the indexes")
    args = parser.parse_args()

    if cfg.backend == "memory":
        print("BACKEND=memory keeps data only inside the running process. "
              "Use BACKEND=opensearch to ingest into OpenSearch, or just run the Streamlit app.")
        return 1
    try:
        report = ingest(args.docs, make_store(cfg), make_embedder(cfg), cfg, args.recreate, progress=print)
    except (OpenSearchError, EmbeddingError, FileNotFoundError, ValueError) as exc:
        print(f"\nIngestion failed: {exc}")
        return 1
    print(f"\nDone: {report.documents} document(s) -> {report.parents} parents, {report.children} children indexed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
