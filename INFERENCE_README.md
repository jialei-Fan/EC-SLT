# 手语视频翻译推理脚本使用说明

这个推理脚本 (`inference.py`) 可以让你使用预训练的GFSLT-VLP模型将手语视频翻译成文本句子。

## 依赖要求

确保你已经安装了所有必需的依赖：
```bash
pip install -r requirements.txt
```

## 使用方法

### 基本用法

#### 1. 从图片目录翻译（图片序列）

如果你的手语视频以图片序列的形式存储在一个目录中：

```bash
python inference.py \
    --input /path/to/image/directory \
    --input-type images \
    --checkpoint /path/to/checkpoint.pth \
    --config ./configs/config_gloss_free.yaml
```

#### 2. 从视频文件翻译

如果你的手语视频是一个视频文件（如.mp4, .avi等）：

```bash
python inference.py \
    --input /path/to/video.mp4 \
    --input-type video \
    --checkpoint /path/to/checkpoint.pth \
    --config ./configs/config_gloss_free.yaml
```

### 参数说明

- `--input` (必需): 输入视频文件路径或图片目录路径
- `--input-type` (可选): 输入类型，`images`（图片目录）或`video`（视频文件），默认为`images`
- `--checkpoint` (必需): 模型checkpoint路径（.pth文件）
- `--config` (可选): 配置文件路径，默认为`./configs/config_gloss_free.yaml`
- `--output` (可选): 输出文件路径，如果不指定则打印到stdout
- `--device` (可选): 设备，`cuda`或`cpu`，默认为`cuda`
- `--max-length` (可选): 最大视频帧数，默认为300
- `--input-size` (可选): 输入图片尺寸，默认为224
- `--resize` (可选): resize尺寸，默认为256
- `--max-new-tokens` (可选): 最大生成token数，默认为150
- `--num-beams` (可选): beam search的beam数，默认为4

### 完整示例

```bash
# 从图片目录翻译，保存结果到文件
python inference.py \
    --input ./test_video/images \
    --input-type images \
    --checkpoint ./out/Gloss_free/best_checkpoint.pth \
    --config ./configs/config_gloss_free.yaml \
    --output translation_result.txt \
    --device cuda \
    --max-new-tokens 150 \
    --num-beams 4

# 从视频文件翻译，直接打印结果
python inference.py \
    --input ./test_video.mp4 \
    --input-type video \
    --checkpoint out/Gloss_free/best_checkpoint.pth \
    --config configs/config_gloss_free.yaml
```

## 预训练模型路径配置

脚本会自动检测配置文件中的模型路径。如果你的配置文件使用了绝对路径（如`/homedata/...`），脚本会尝试将其替换为相对路径（`./pretrain_models/...`）。

确保你的预训练模型目录结构如下：

```
pretrain_models/
├── MBart_trimmed/
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── sentencepiece.bpe.model
│   ├── special_tokens_map.json
│   └── tokenizer_config.json
└── mytran/
    ├── config.json
    └── pytorch_model.bin
```

## 注意事项

1. **GPU推荐**: 建议使用GPU（`--device cuda`）进行推理，CPU推理会非常慢。
2. **视频格式**: 支持的视频格式取决于OpenCV支持（通常包括.mp4, .avi, .mov等）。
3. **图片格式**: 支持的图片格式包括.png, .jpg, .jpeg。
4. **Checkpoint文件**: 确保checkpoint文件是训练完成后的模型权重文件（通常为`best_checkpoint.pth`或`checkpoint.pth`）。

## 输出格式

翻译结果会以文本形式输出，默认打印到stdout。如果指定了`--output`参数，结果会保存到指定文件中。

## 故障排除

1. **CUDA out of memory**: 如果遇到显存不足，可以尝试：
   - 减小`--max-length`参数
   - 减小`--input-size`参数
   - 使用更小的模型

2. **无法加载checkpoint**: 确保checkpoint路径正确，且文件完整。

3. **无法读取视频/图片**: 检查文件路径是否正确，文件是否存在且格式支持。

4. **配置文件错误**: 确保配置文件路径正确，且配置文件中指定的模型路径存在。

cd /home/fan/project/GFSLT-VLP
python collab_infer.py cloud \
  --ip 0.0.0.0 --port 9002 \
  --config configs/config_gloss_free.yaml \
  --checkpoint out/Gloss_free/best_checkpoint.pth \
  --device cuda