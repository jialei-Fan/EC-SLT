"""
手语视频翻译推理脚本
用于将手语视频翻译成文本句子
"""

import torch
import torch.nn as nn
import argparse
import yaml
import cv2
import numpy as np
from PIL import Image
from pathlib import Path
from torchvision import transforms
from torch.nn.utils.rnn import pad_sequence
from transformers import MBartTokenizer
from collections import OrderedDict

from models import gloss_free_model
from definition import *
import utils as utils
from hpman.m import _


def load_video_from_images(image_dir, max_length=300, input_size=224, resize=256):
    """
    从图片目录加载视频帧
    
    Args:
        image_dir: 图片目录路径
        max_length: 最大帧数
        input_size: 输入图片尺寸
        resize: resize尺寸
        
    Returns:
        imgs: 预处理后的视频帧张量 [T, 3, H, W]
        length: 视频帧数
    """
    # 获取所有图片文件（按文件名排序）
    image_dir = Path(image_dir)
    image_paths = sorted([str(p) for p in image_dir.glob('*.png')] + 
                         [str(p) for p in image_dir.glob('*.jpg')] + 
                         [str(p) for p in image_dir.glob('*.jpeg')])
    
    if len(image_paths) == 0:
        raise ValueError(f"在 {image_dir} 中没有找到图片文件")
    
    # 如果帧数超过max_length，进行采样
    if len(image_paths) > max_length:
        indices = np.linspace(0, len(image_paths) - 1, max_length, dtype=int)
        image_paths = [image_paths[i] for i in indices]
    
    # 数据变换
    data_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    # 数据增强（测试时使用中心裁剪）
    crop_rect, resize_size = utils.data_augmentation(
        resize=(resize, resize), 
        crop_size=input_size, 
        is_train=False
    )
    
    imgs = torch.zeros(len(image_paths), 3, input_size, input_size)
    batch_image = []
    
    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"无法读取图片: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        batch_image.append(img)
    
    # 处理每张图片
    for i, img in enumerate(batch_image):
        img = img.resize(resize_size)
        img = data_transform(img).unsqueeze(0)
        imgs[i, :, :, :] = img[:, :, crop_rect[1]:crop_rect[3], crop_rect[0]:crop_rect[2]]
    
    return imgs, len(image_paths)


def load_video_from_file(video_path, max_length=300, input_size=224, resize=256):
    """
    从视频文件加载视频帧
    
    Args:
        video_path: 视频文件路径
        max_length: 最大帧数
        input_size: 输入图片尺寸
        resize: resize尺寸
        
    Returns:
        imgs: 预处理后的视频帧张量 [T, 3, H, W]
        length: 视频帧数
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    
    if len(frames) == 0:
        raise ValueError(f"视频文件中没有帧")
    
    # 如果帧数超过max_length，进行采样
    if len(frames) > max_length:
        indices = np.linspace(0, len(frames) - 1, max_length, dtype=int)
        frames = [frames[i] for i in indices]
    
    # 数据变换
    data_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    
    # 数据增强（测试时使用中心裁剪）
    crop_rect, resize_size = utils.data_augmentation(
        resize=(resize, resize), 
        crop_size=input_size, 
        is_train=False
    )
    
    imgs = torch.zeros(len(frames), 3, input_size, input_size)
    batch_image = []
    
    for frame in frames:
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        batch_image.append(img)
    
    # 处理每张图片
    for i, img in enumerate(batch_image):
        img = img.resize(resize_size)
        img = data_transform(img).unsqueeze(0)
        imgs[i, :, :, :] = img[:, :, crop_rect[1]:crop_rect[3], crop_rect[0]:crop_rect[2]]
    
    return imgs, len(frames)


def preprocess_video_for_model(imgs, length, max_length=300, input_size=224):
    """
    预处理视频以便输入模型（padding等）
    
    Args:
        imgs: 视频帧张量 [T, 3, H, W]
        length: 原始视频长度
        max_length: 最大长度
        input_size: 输入尺寸
        
    Returns:
        padded_video: padding后的视频 [T_padded, 3, H, W]
        video_length: padding后的长度
        attention_mask: attention mask
    """
    # Padding策略（与datasets.py中的collate_fn一致）
    left_pad = 8
    # 计算right_pad，使总长度为4的倍数
    right_pad_size = int(np.ceil(length / 4.0)) * 4 - length + 8
    max_len_padded = length + left_pad + right_pad_size
    
    # 进行padding
    padded_video = torch.cat(
        (
            imgs[0:1].expand(left_pad, -1, -1, -1),  # 左侧padding
            imgs,
            imgs[-1:].expand(right_pad_size, -1, -1, -1),  # 右侧padding
        ),
        dim=0
    )
    
    video_length = int(np.ceil(length / 4.0) * 4 + 16)
    padded_video = padded_video[:video_length]
    
    # 计算attention mask（与datasets.py中的collate_fn一致）
    # 经过conv_2d和conv_1d后，长度会发生变化
    src_length_batch = torch.tensor([video_length])
    new_src_lengths = (((src_length_batch - 5 + 1) / 2) - 5 + 1) / 2
    new_src_lengths = new_src_lengths.long()
    
    # 生成mask（与datasets.py一致）
    mask_gen = []
    for i in new_src_lengths:
        tmp = torch.ones([i.item()]) + 7
        mask_gen.append(tmp)
    mask_gen = pad_sequence(mask_gen, padding_value=PAD_IDX, batch_first=True)
    attention_mask = (mask_gen != PAD_IDX).long()
    
    return padded_video, video_length, attention_mask[0]  # 返回单个mask


def load_model(config, args, checkpoint_path=None, device='cuda'):
    """
    加载模型
    
    Args:
        config: 配置文件字典
        args: 参数
        checkpoint_path: checkpoint路径（可选）
        device: 设备
        
    Returns:
        model: 加载好的模型
        tokenizer: tokenizer
    """
    # 加载tokenizer
    tokenizer = MBartTokenizer.from_pretrained(
        config['model']['tokenizer'], 
        src_lang='de_DE', 
        tgt_lang='de_DE'
    )
    
    # 创建模型
    print("正在创建模型...")
    model = gloss_free_model(config, args, embed_dim=1024)
    
    # 如果有checkpoint，加载权重
    if checkpoint_path:
        print(f"正在从 {checkpoint_path} 加载模型权重...")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 检测checkpoint类型：VLP checkpoint还是完整GFSLT模型checkpoint
        
        if 'model' in checkpoint:
                ret = model.load_state_dict(checkpoint['model'], strict=True)
        else:
                ret = model.load_state_dict(checkpoint, strict=True)
        print("模型权重加载完成")
        if ret.missing_keys:
            print(f"警告：缺失 {len(ret.missing_keys)} 个keys")
        if ret.unexpected_keys:
            print(f"警告：意外 {len(ret.unexpected_keys)} 个keys")
    
    # 移动到设备（注意：模型代码中硬编码了.cuda()，所以需要在CUDA上运行）
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA不可用，但模型需要在CUDA上运行。请检查CUDA安装或使用GPU设备。")
        model = model.cuda()
        print(f"模型已移动到 {device}")
    else:
        raise RuntimeError("此模型需要在CUDA上运行。模型代码中硬编码了.cuda()调用。")
    
    model.eval()
    return model, tokenizer


def translate_video(model, tokenizer, video_tensor, video_length, attention_mask, device='cuda', 
                    max_new_tokens=150, num_beams=4):
    """
    翻译手语视频
    
    Args:
        model: 模型
        tokenizer: tokenizer
        video_tensor: 视频张量 [T, 3, H, W]
        video_length: 视频长度
        attention_mask: attention mask
        device: 设备
        max_new_tokens: 最大生成token数
        num_beams: beam search的beam数
        
    Returns:
        translated_text: 翻译结果文本
    """
    # 准备输入
    # 注意：input_ids不应该有batch维度，因为backbone会将所有帧处理后再按batch分割
    # attention_mask需要有batch维度，因为mbart需要[batch_size, seq_len]格式
    
    # 确保video_tensor的维度正确：[T, 3, H, W]
    if len(video_tensor.shape) == 5:
        # 如果有多余的batch维度，移除它
        if video_tensor.shape[0] == 1:
            video_tensor = video_tensor.squeeze(0)
        else:
            raise ValueError(f"video_tensor的维度不正确: {video_tensor.shape}, 期望 [T, 3, H, W]")
    elif len(video_tensor.shape) != 4:
        raise ValueError(f"video_tensor的维度不正确: {video_tensor.shape}, 期望 [T, 3, H, W]")
    
    src_input = {
        'input_ids': video_tensor,  # [T, 3, H, W] - 没有batch维度
        'attention_mask': attention_mask.unsqueeze(0) if len(attention_mask.shape) == 1 else attention_mask,  # [1, max_seq_len] - 需要batch维度
        'src_length_batch': torch.tensor([video_length]),  # [1] - batch中只有一个视频
        'new_src_length_batch': torch.tensor([attention_mask.shape[0]]),  # [1]
    }
    
    # 移动到设备（注意：模型代码中硬编码了.cuda()，所以需要在CUDA上运行）
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA不可用，但模型需要在CUDA上运行。请检查CUDA安装或使用GPU设备。")
        model = model.cuda()
        src_input['input_ids'] = src_input['input_ids'].cuda()
        src_input['attention_mask'] = src_input['attention_mask'].cuda()
        src_input['src_length_batch'] = src_input['src_length_batch'].cuda()
        src_input['new_src_length_batch'] = src_input['new_src_length_batch'].cuda()
    else:
        raise RuntimeError("此模型需要在CUDA上运行。模型代码中硬编码了.cuda()调用。")
    
    # 生成翻译
    with torch.no_grad():
        output = model.generate(
            src_input=src_input,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            decoder_start_token_id=tokenizer.lang_code_to_id['de_DE']
        )
    
    # 解码结果
    translated_text = tokenizer.decode(output[0], skip_special_tokens=True)
    
    return translated_text


def main():
    parser = argparse.ArgumentParser('手语视频翻译推理脚本')
    parser.add_argument('--input', type=str, required=True, 
                        help='输入视频文件路径或图片目录路径')
    parser.add_argument('--input-type', type=str, default='images', choices=['images', 'video'],
                        help='输入类型：images（图片目录）或video（视频文件）')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型checkpoint路径（.pth文件）')
    parser.add_argument('--config', type=str, default='./configs/config_gloss_free.yaml',
                        help='配置文件路径')
    parser.add_argument('--output', type=str, default=None,
                        help='输出文件路径（可选，如果不指定则打印到stdout）')
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备（cuda或cpu）')
    parser.add_argument('--max-length', type=int, default=300,
                        help='最大视频帧数')
    parser.add_argument('--input-size', type=int, default=224,
                        help='输入图片尺寸')
    parser.add_argument('--resize', type=int, default=256,
                        help='resize尺寸')
    parser.add_argument('--max-new-tokens', type=int, default=150,
                        help='最大生成token数')
    parser.add_argument('--num-beams', type=int, default=4,
                        help='beam search的beam数')
    
    args = parser.parse_args()
    
    # 解析hpman配置
    _.parse_file(Path(__file__).resolve().parent)
    
    # 加载配置文件
    print(f"正在加载配置文件: {args.config}")
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    
    # 更新config路径为相对路径（如果使用默认配置）
    if 'homedata' in config['model']['tokenizer']:
        # 使用pretrain_models目录中的模型
        config['model']['tokenizer'] = './pretrain_models/MBart_trimmed'
        config['model']['transformer'] = './pretrain_models/MBart_trimmed'
        config['model']['visual_encoder'] = './pretrain_models/mytran'
    
    # 加载视频
    print(f"正在加载视频: {args.input}")
    if args.input_type == 'images':
        video_tensor, length = load_video_from_images(
            args.input, 
            max_length=args.max_length,
            input_size=args.input_size,
            resize=args.resize
        )
    else:
        video_tensor, length = load_video_from_file(
            args.input,
            max_length=args.max_length,
            input_size=args.input_size,
            resize=args.resize
        )
    print(f"视频加载完成，共 {length} 帧")
    
    # 预处理视频
    print("正在预处理视频...")
    padded_video, video_length, attention_mask = preprocess_video_for_model(
        video_tensor, 
        length,
        max_length=args.max_length,
        input_size=args.input_size
    )
    
    # 加载模型
    model, tokenizer = load_model(config, args, checkpoint_path=args.checkpoint, device=args.device)
    
    # 翻译视频
    print("正在翻译视频...")
    translated_text = translate_video(
        model,
        tokenizer,
        padded_video,
        video_length,
        attention_mask,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams
    )
    
    # 输出结果
    print("\n" + "="*50)
    print("翻译结果:")
    print(translated_text)
    print("="*50 + "\n")
    
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(translated_text)
        print(f"结果已保存到: {args.output}")


if __name__ == '__main__':
    main()

