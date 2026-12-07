"""生成示例图；只创建缺失文件，保留用户已有图片。"""
import argparse
from pathlib import Path
import sys

_DOCS = Path(__file__).resolve().parents[2]
if str(_DOCS) not in sys.path:
    sys.path.insert(0, str(_DOCS))
from sample_images import generate_samples, save_solid_png


def main(output_dir=None):
    root = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent / "images"
    generate_samples(root, ('receipt', 'error', 'product', 'chart'))
    print(f"OK: synthetic samples under {root} (existing paths kept)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="输出到独立目录，保留原有样例")
    main(parser.parse_args().output_dir)
