"""检查清洗产物、划分互斥性和复核题组归属。"""

import argparse
import json
from pathlib import Path

from clean import DEFAULT_DATA_DIR, file_stats, verify_splits
from src.data import read_split


def check(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    splits = {}
    for name in ("train", "valid", "test"):
        path = directory / f"{name}.jsonl"
        fingerprint = file_stats(path)
        if (fingerprint["sha256"] != manifest["split_sha256"][name]
                or fingerprint["lines"] != manifest["split_counts"][name]):
            raise ValueError(f"{path} 与清洗清单不一致")
        splits[name] = read_split(directory, name)
    review = manifest.get("review", {})
    groups = review.get("locked_group_ids", [])
    verify_splits(splits, groups)
    eligible = {row["group_id"] for rows in splits.values() for row in rows}
    for entry in review.get("records", []):
        group_id = entry["group_id"]
        if group_id in eligible and group_id not in groups:
            raise ValueError(f"复核题未锁定：{entry['sample_id']}")
        if group_id not in eligible and not entry["reason"]:
            raise ValueError(f"复核题缺少剔除说明：{entry['sample_id']}")
    print(f"{directory}：{manifest['split_counts']}，锁定题组 {len(groups)}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--compare", type=Path, help="可选，另一种原始目录布局生成的清洗目录")
    args = parser.parse_args()
    try:
        first = check(args.data_dir)
        if args.compare is None:
            return
        if not (args.compare / "manifest.json").is_file():
            raise ValueError(
                f"{args.compare / 'manifest.json'} 不存在，请先生成第二份清洗产物后再比较。"
                "只校验本地数据时可省略 --compare。"
            )
        second = check(args.compare)
        for field in ("sources", "raw_files", "split_sha256", "source_label_map", "review",
                      "duplicate_decisions_sha256"):
            if first.get(field) != second.get(field):
                raise ValueError(f"两种布局的 {field} 不一致")
        print("两种布局的原始文件记录、标签映射、复核结果及三集 SHA-256 一致")
    except (OSError, ValueError) as error:
        parser.exit(1, f"数据校验失败：{error}\n")


if __name__ == "__main__":
    main()
