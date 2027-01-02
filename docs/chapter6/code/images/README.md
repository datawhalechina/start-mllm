本目录下的示例图默认**不会**随仓库提供二进制文件，避免体积膨胀。

首次跑 `eval_vlm_dataset.py` 前，在**仓库根目录**执行：

```bash
python docs/chapter6/code/create_placeholder_images.py
```

生成的是示例图（包含界面、报错与柱状图），用于跑通评测链路和基础核对；评估真实业务场景时，请替换为自有截图并同步修改 `sample_eval_dataset.jsonl`。
