import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from model import get_model
import torchvision.transforms as T
import os
import matplotlib


# ========== 核心修复：配置matplotlib支持中文 ==========
def setup_matplotlib_chinese():
    """配置matplotlib显示中文（Windows系统）"""
    # 设置字体为Windows自带的中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 优先黑体/微软雅黑
    plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    matplotlib.use('Agg')  # 无GUI环境运行（如服务器/终端）


def create_demo_data():
    """创建演示用的合成数据"""
    # 创建一个简单的合成图像 (224x224x3)
    image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    # 创建对应的mask（模拟32类中的部分类别）
    mask = np.zeros((224, 224), dtype=np.uint8)
    mask[50:100, 50:100] = 5  # 模拟Building（5类）
    mask[150:200, 150:200] = 18  # 模拟Road（18类）
    mask[20:70, 150:200] = 22  # 模拟Sky（22类）
    return image, mask


def demo_unet():
    """演示U-net模型（适配32类CamVid数据集）"""
    print("U-net语义分割模型演示（32类CamVid）")
    print("=" * 50)

    # 设置设备（强制CUDA，和你的训练逻辑一致）
    if not torch.cuda.is_available():
        raise RuntimeError("❌ 必须使用CUDA运行！")
    device = torch.device('cuda')
    print(f"使用设备: {device}")

    # 创建模型（适配32类）
    print("创建U-net模型（32类）...")
    try:
        model = get_model(num_classes=32)  # 改为32类，匹配你的训练模型
        model.to(device)
        model.eval()
        print("✅ 模型创建成功！")
    except Exception as e:
        print(f"❌ 模型创建失败：{e}")
        return

    # 创建演示数据（修复函数调用）
    print("创建演示数据...")
    image, mask = create_demo_data()  # 关键修复：加()调用函数
    print(f"✅ 演示数据创建成功：图像尺寸{image.shape}，Mask尺寸{mask.shape}")

    # 预处理图像
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)

    # 模型预测
    print("进行模型预测...")
    try:
        with torch.no_grad():
            output = model(image_tensor)
            pred = torch.argmax(output.squeeze(), dim=0).cpu().numpy()
        print(f"✅ 预测成功：预测结果尺寸{pred.shape}")
    except Exception as e:
        print(f"❌ 预测失败：{e}")
        return

    # 可视化结果
    print("生成可视化结果...")
    try:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        # 原图
        axes[0].imshow(image)
        axes[0].set_title('原始图像', fontsize=12)
        axes[0].axis('off')
        # 真实mask（修复配色）
        axes[1].imshow(mask, cmap='tab20')
        axes[1].set_title('真实标签（Building/Road/Sky）', fontsize=12)
        axes[1].axis('off')
        # 预测结果
        axes[2].imshow(pred, cmap='tab20')
        axes[2].set_title('预测结果', fontsize=12)
        axes[2].axis('off')

        plt.tight_layout()
        # 确保保存目录存在
        os.makedirs('./demo_results', exist_ok=True)
        plt.savefig('./demo_results/unet_demo_result.png', dpi=150, bbox_inches='tight')
        plt.close()  # 释放内存
        print("✅ 演示结果已保存为：./demo_results/unet_demo_result.png")
    except Exception as e:
        print(f"❌ 可视化失败：{e}")
        return

    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数统计:")
    print(f"总参数数量: {total_params:,}")
    print(f"可训练参数数量: {trainable_params:,}")
    print("\n🎉 演示完成！")


if __name__ == '__main__':
    # 先配置中文显示
    setup_matplotlib_chinese()
    # 检查必要的包
    try:
        import matplotlib
    except ImportError:
        print("❌ 缺少matplotlib，请安装：pip install matplotlib")
        exit(1)

    demo_unet()