使用 U-Net模型训练List肝脏肿瘤分割数据集并_来完成肝脏肿瘤分割任务
@[toc]

List肝脏肿瘤分割数据集，.png格式，背景0像素，肿瘤1像素，肝脏2像素。mask标签。1854张。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1e621e3377534a25801042bf85835e2d.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/aec008a3b751433ea3947ffb466559ba.png)
1![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/560a26d4147e4be9973c0ce3a2257cd2.png)

使用 **U-Net** 模型来完成肝脏肿瘤分割任务。以下是完整的流程，包括安装依赖、准备数据集、训练模型、评估模型、推理代码以及构建GUI应用程序。

---

### **1. 安装依赖**

确保安装了必要的Python库：

```bash
pip install torch torchvision matplotlib opencv-python-headless numpy scikit-image PyQt5 segmentation-models-pytorch
```

---

### **2. 准备数据集**

#### 数据集描述

- 图像数量：1854张。
- Mask标签：PNG格式，像素值为：
  - 背景：0
  - 肿瘤：1
  - 肝脏：2

假设你的数据集已组织如下：

```
liver_tumor_dataset/
├── images/
│   ├── train/
│   │   ├── img1.png
│   │   └── ...
│   └── val/
│       ├── img501.png
│       └── ...
└── masks/
    ├── train/
    │   ├── mask1.png
    │   └── ...
    └── val/
        ├── mask501.png
        └── ...
```

---

### **3. 自定义数据集类**

创建一个自定义的 `Dataset` 类来加载图像和对应的mask。

```python
import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class LiverTumorDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = os.listdir(image_dir)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.images[idx].replace('.png', '_mask.png'))
        
        # 加载图像和mask
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path), dtype=np.int64)  # 确保mask是整数类型
        
        if self.transform:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations['image']
            mask = augmentations['mask']

        return image, mask
```

---

### **4. 配置和训练 U-Net 模型**

#### 数据增强与加载

```python
from albumentations import Compose, Resize, Normalize, HorizontalFlip, VerticalFlip

# 数据增强
transform = Compose([
    Resize(256, 256),  # 统一调整图像大小
    HorizontalFlip(p=0.5),
    VerticalFlip(p=0.5),
    Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

# 加载训练集和验证集
train_dataset = LiverTumorDataset(
    image_dir='./path/to/train/images',
    mask_dir='./path/to/train/masks',
    transform=transform
)
val_dataset = LiverTumorDataset(
    image_dir='./path/to/val/images',
    mask_dir='./path/to/val/masks',
    transform=transform
)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=8, shuffle=False)
```

#### 使用 `segmentation_models_pytorch` 加载 U-Net

```python
import torch
import torch.nn as nn
from segmentation_models_pytorch import Unet
from segmentation_models_pytorch.losses import DiceLoss
from torch.optim import Adam

# 定义模型
model = Unet(encoder_name="resnet34", encoder_weights="imagenet", classes=3, activation=None).cuda()

# 损失函数和优化器
criterion = DiceLoss(mode='multiclass')
optimizer = Adam(model.parameters(), lr=1e-4)

# 训练函数
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=20):
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, masks in train_loader:
            images = images.cuda()
            masks = masks.long().cuda()

            outputs = model(images)
            loss = criterion(outputs, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")

        # 验证阶段
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images = images.cuda()
                masks = masks.long().cuda()

                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()

        print(f"Validation Loss: {val_loss/len(val_loader):.4f}")
```

运行训练代码：

```python
train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=20)
```

---

### **5. 推理代码**

编写推理代码，用于分割单张图片中的肝脏和肿瘤区域：

```python
import cv2
import numpy as np
import torch
from torchvision import transforms

def segment_image(image_path, model):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # 加载并预处理图像
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).cuda()

    # 模型预测
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()

    # 将预测结果转换为彩色图像
    colored_mask = np.zeros((pred_mask.shape[0], pred_mask.shape[1], 3), dtype=np.uint8)
    colored_mask[pred_mask == 0] = [0, 0, 0]  # 背景
    colored_mask[pred_mask == 1] = [255, 0, 0]  # 肿瘤
    colored_mask[pred_mask == 2] = [0, 255, 0]  # 肝脏

    return colored_mask

# 示例用法
image_path = './path/to/test/image.png'
colored_mask = segment_image(image_path, model)
cv2.imshow('Segmented Image', colored_mask)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

---

### **6. 构建GUI应用程序**

使用PyQt5构建一个简单的GUI应用程序，用于选择图片并展示分割结果：

```python
import sys
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QLabel, QFileDialog
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt
import cv2

class App(QWidget):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.initUI()

    def initUI(self):
        self.setWindowTitle('肝脏肿瘤分割系统')

        layout = QVBoxLayout()

        self.image_label = QLabel(self)
        layout.addWidget(self.image_label)

        self.select_button = QPushButton('选择图片', self)
        self.select_button.clicked.connect(self.select_image)
        layout.addWidget(self.select_button)

        self.setLayout(layout)
        self.show()

    def select_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image Files (*.png *.jpg *.jpeg)", options=options)
        if file_name:
            self.segment_and_show(file_name)

    def segment_and_show(self, image_path):
        segmented_image = segment_image(image_path, self.model)
        height, width, channel = segmented_image.shape
        bytes_per_line = 3 * width
        q_img = QImage(segmented_image.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img)
        self.image_label.setPixmap(pixmap)

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = App(model)  # 将训练好的模型传入
    sys.exit(app.exec_())
```

---

### **7. 运行**

1. 确保所有路径和参数正确无误。
2. 训练模型后保存权重文件（如 `best.pth`）。
3. 在推理代码和GUI中加载训练好的模型权重。
4. 启动GUI应用程序，选择测试图片进行分割。

从安装依赖、准备数据集、训练U-Net模型、评估模型、推理代码到构建GUI应用程序.

仅供参考，同学。
