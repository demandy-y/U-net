import argparse
import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from model import get_model
import albumentations as A  # 和训练保持一致的预处理库
from albumentations.pytorch import ToTensorV2
from datasets.CamVid_dataloader11 import Cam_COLORMAP  # 32类颜色映射


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', type=str,
                        default=r'D:\pycharmproject\data\CamVid\test',  # 和train/val同目录
                        help='Input image or folder (测试集图片目录)')
    parser.add_argument('--checkpoint', type=str, default='./checkpoint/unet_32class_best.pth',
                        help='Checkpoint path (32类模型)')
    parser.add_argument('--model', type=str, default='unet', help='Segmentation head')
    parser.add_argument('--num_classes', type=int, default=32, help='Number of classes (必须和训练一致：32)')
    parser.add_argument('--save_dir', type=str, default='./predictions', help='Directory to save results')
    parser.add_argument('--overlay', type=bool, default=True, help='Save overlay image')
    parser.add_argument('--input_size', type=tuple, default=(480, 352), help='和训练一致的输入尺寸：(高, 宽)')
    return parser.parse_args()


def load_image(image_path, input_size):
    """
    修复：和训练保持一致的预处理逻辑（albumentations）
    """
    # 读取原始图片
    raw_img = Image.open(image_path).convert('RGB')
    img_np = np.array(raw_img)

    # 预处理（和CamVid_dataloader11.py完全一致）
    transform = A.Compose([
        A.Resize(height=input_size[0], width=input_size[1]),  # 匹配训练尺寸
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])
    # 转换为tensor（增加batch维度）
    img_tensor = transform(image=img_np)['image'].unsqueeze(0)

    return img_tensor, raw_img, img_np.shape[:2]  # tensor, 原始PIL图, 原始尺寸(h,w)


# 32类mask转彩色图（复用训练的Cam_COLORMAP）
def mask_to_color(mask):
    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for label in range(len(Cam_COLORMAP)):
        color_mask[mask == label] = Cam_COLORMAP[label]
    return color_mask


def save_mask(mask, save_path, raw_size):
    """
    修复：将预测的小尺寸mask恢复为原始图片尺寸
    """
    color_mask = mask_to_color(mask)
    # 恢复原始尺寸（和输入图片对齐）
    color_mask = Image.fromarray(color_mask).resize(raw_size[::-1], resample=Image.NEAREST)  # (w,h)
    color_mask.save(save_path)


def overlay_mask_on_image(raw_image, mask, raw_size, alpha=0.6):
    """
    修复：mask先恢复原始尺寸再叠加
    """
    mask_color = mask_to_color(mask)
    # 先resize到原始尺寸，再和原图叠加
    mask_pil = Image.fromarray(mask_color).resize(raw_size[::-1], resample=Image.NEAREST)
    blended = Image.blend(raw_image, mask_pil, alpha=alpha)
    return blended


def predict(args):
    # 强制CUDA（和训练一致，禁止CPU）
    if not torch.cuda.is_available():
        raise RuntimeError("❌ 必须使用CUDA运行，训练时强制CUDA！")
    device = torch.device('cuda')
    print(f"✅ Device: {device}")

    # 加载32类模型
    model = get_model(num_classes=args.num_classes)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    # 兼容训练时保存的权重（忽略class_weights）
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print(f"✅ 加载模型成功：{args.checkpoint} (32类)")

    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)

    # 修复：单张/批量预测的路径逻辑
    if os.path.isdir(args.image_dir):
        image_list = [os.path.join(args.image_dir, f) for f in os.listdir(args.image_dir)
                      if f.lower().endswith(('jpg', 'png', 'jpeg'))]
        if len(image_list) == 0:
            raise ValueError(f"❌ 目录{args.image_dir}中未找到图片（jpg/png/jpeg）")
    else:
        # 单张图片：直接用image_dir作为路径
        if not os.path.exists(args.image_dir):
            raise FileNotFoundError(f"❌ 单张图片路径不存在：{args.image_dir}")
        image_list = [args.image_dir]

    print(f"🔎 Found {len(image_list)} images to predict.")

    # 批量预测
    for img_path in tqdm(image_list, desc="预测进度"):
        try:
            # 加载图片（带原始尺寸）
            img_tensor, raw_img, raw_size = load_image(img_path, args.input_size)
            img_tensor = img_tensor.to(device)

            # 模型预测
            with torch.no_grad():
                output = model(img_tensor)
                pred = torch.argmax(output.squeeze(), dim=0).cpu().numpy()  # (480,352)

            # 保存结果
            base_name = os.path.basename(img_path).split('.')[0]

            # 保存mask（恢复原始尺寸）
            mask_save_path = os.path.join(args.save_dir, f"{base_name}_mask.png")
            save_mask(pred, mask_save_path, raw_size)

            # 保存overlay（可选）
            if args.overlay:
                overlay_img = overlay_mask_on_image(raw_img, pred, raw_size)
                overlay_save_path = os.path.join(args.save_dir, f"{base_name}_overlay.png")
                overlay_img.save(overlay_save_path)

        except Exception as e:
            print(f"\n❌ 处理图片{img_path}失败：{str(e)}")
            continue

    print(f"\n🎉 Prediction done! 结果保存至：{args.save_dir}")


if __name__ == '__main__':
    args = parse_arguments()
    predict(args)