import os
from PIL import Image
import albumentations as A
from albumentations.pytorch.transforms import ToTensorV2
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch

# 32类CamVid完整类别名称
Cam_CLASSES = [
    "Void", "Animal", "Archway", "Bicyclist", "Bridge", "Building",
    "Car", "CartLuggagePram", "Child", "Column_Pole", "Fence",
    "LaneMkgsDriv", "LaneMkgsNonDriv", "Misc_Text", "MotorcycleScooter",
    "OtherMoving", "ParkingBlock", "Pedestrian", "Road", "RoadShoulder",
    "Sidewalk", "SignSymbol", "Sky", "SUVPickupTruck", "TrafficCone",
    "TrafficLight", "Train", "Tree", "Truck_Bus", "Tunnel",
    "VegetationMisc", "Wall"
]

# 32类CamVid完整RGB颜色映射
Cam_COLORMAP = [
    [0, 0, 0],  # Void
    [64, 128, 64],  # Animal
    [192, 0, 128],  # Archway
    [0, 128, 192],  # Bicyclist
    [0, 128, 64],  # Bridge
    [128, 0, 0],  # Building
    [64, 0, 128],  # Car
    [64, 0, 192],  # CartLuggagePram
    [192, 128, 64],  # Child
    [192, 192, 128],  # Column_Pole
    [64, 64, 128],  # Fence
    [128, 0, 192],  # LaneMkgsDriv
    [192, 0, 64],  # LaneMkgsNonDriv
    [128, 128, 64],  # Misc_Text
    [192, 0, 192],  # MotorcycleScooter
    [128, 64, 64],  # OtherMoving
    [64, 192, 128],  # ParkingBlock
    [64, 64, 0],  # Pedestrian
    [128, 64, 128],  # Road
    [128, 128, 192],  # RoadShoulder
    [0, 0, 192],  # Sidewalk
    [192, 128, 128],  # SignSymbol
    [128, 128, 128],  # Sky
    [64, 128, 192],  # SUVPickupTruck
    [0, 0, 64],  # TrafficCone
    [0, 64, 64],  # TrafficLight
    [192, 64, 128],  # Train
    [128, 128, 0],  # Tree
    [192, 128, 192],  # Truck_Bus
    [64, 0, 64],  # Tunnel
    [192, 192, 0],  # VegetationMisc
    [64, 192, 0]  # Wall
]


def mask_to_class(mask):
    """32类RGB掩码转类别索引（适配所有颜色）"""
    mask_class = np.zeros((mask.shape[0], mask.shape[1]), dtype=np.int64)
    for idx, color in enumerate(Cam_COLORMAP):
        color = np.array(color)
        matches = np.all(mask == color, axis=-1)
        mask_class[matches] = idx
    return mask_class


class CamVidDataset(Dataset):
    def __init__(self, image_dir, label_dir, train=True):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.Cam_CLASSES = Cam_CLASSES  # 暴露类别名称，方便训练脚本统计

        # 优化数据增强：保留小众类别特征（仅水平翻转，无垂直翻转）
        if train:
            self.transform = A.Compose([
                A.Resize(320, 352),  # 适配U-Net尺寸（352是16的倍数，避免尺寸不匹配）
                A.HorizontalFlip(p=0.5),  # 温和增强，不丢失小众类别
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.Resize(320, 352),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2(),
            ])

        self.images = sorted(os.listdir(image_dir))
        self.labels = sorted(os.listdir(label_dir))
        assert len(self.images) == len(self.labels), "Images and labels count mismatch!"

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        label_path = os.path.join(self.label_dir, self.labels[idx])

        # 强制RGB，避免灰度图问题
        image = np.array(Image.open(img_path).convert("RGB"))
        label_rgb = np.array(Image.open(label_path).convert("RGB"))

        # 32类掩码转换
        mask = mask_to_class(label_rgb)

        transformed = self.transform(image=image, mask=mask)
        return transformed['image'], transformed['mask'].long()


def get_dataloader(data_path, batch_size=4, num_workers=4):
    """适配32类的DataLoader（路径匹配train_label/val_label）"""
    train_dir = os.path.join(data_path, 'train')
    val_dir = os.path.join(data_path, 'val')
    trainlabel_dir = os.path.join(data_path, 'train_label')
    vallabel_dir = os.path.join(data_path, 'val_label')

    train_dataset = CamVidDataset(train_dir, trainlabel_dir, train=True)
    val_dataset = CamVidDataset(val_dir, vallabel_dir, train=False)

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        pin_memory=True,
        num_workers=num_workers,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        batch_size=batch_size,
        pin_memory=True,
        num_workers=num_workers
    )
    return train_loader, val_loader


# 测试代码（可选）
if __name__ == "__main__":
    DATA_PATH = r"D:\pycharmproject\data\CamVid"
    train_loader, val_loader = get_dataloader(DATA_PATH, batch_size=2)
    for images, masks in train_loader:
        print(f"图片形状: {images.shape}")  # [2, 3, 480, 352]
        print(f"标签形状: {masks.shape}")  # [2, 480, 352]
        print(f"标签类别范围: {torch.min(masks)} ~ {torch.max(masks)}")  # 0~31
        break