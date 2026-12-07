"""本地演示错误码查询；不连接网络，也不执行排障命令。"""
import json
from pathlib import Path
import re

CATALOG = Path(__file__).resolve().parent / "chapter8" / "app" / "error_catalog.json"


def knowledge_lookup(error_keywords):
    if not isinstance(error_keywords, str) or not error_keywords.strip():
        raise ValueError("error_keywords must be a non-empty string.")
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    tokens = set(re.findall(r"[A-Z0-9_]+", error_keywords.upper()))
    matches = [entry for entry in catalog["entries"] if entry["code"] in tokens]
    return {
        "status": "ok" if matches else "not_found",
        "query": error_keywords,
        "source": "error_catalog.json",
        "scope": catalog["scope"],
        "matches": matches,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("error_keywords", help="例如 E_DB_CONNECT；未知代码返回 not_found")
    print(json.dumps(knowledge_lookup(parser.parse_args().error_keywords), ensure_ascii=False, indent=2))
