示例图由脚本生成，不默认提交到 Git。

在**仓库根目录**执行：

```bash
python docs/chapter4/code/create_placeholder_images.py
```

再运行 `python docs/chapter4/code/prepare_dataset_manifest.py`，含图样本的 `image_exists` 应为 `true`；纯文本样本 `sample-007` 没有图片，该字段为 `false`。
