# EAST: An Efficient and Accurate Scene Text Detector

## Giới thiệu
Re-implementation & **cải tiến** [EAST (CVPR 2017)](https://arxiv.org/abs/1704.03155).  
Mục tiêu: **phát hiện văn bản tự nhiên** bằng mạng end-to-end **đơn giản, nhanh, chính xác**.

---

## Kiến trúc tổng thể

<p align="center">
  <img src="assets/east.jpg" width="80%">
</p>

1. **Backbone** → trích xuất đa cấp  
2. **Feature Merging** → upsample + skip connection  
3. **Output** → **Score Map** + **Geometry Map (RBOX: d₁,d₂,d₃,d₄,θ)**

---

## Cải tiến chính

| Thành phần       | Gốc (Paper)     | **Bản này**         |
|------------------|-----------------|---------------------|
| **Backbone**     | PVANet          | **ResNet-50** (pretrained) |
| **Loss (Score)** | Balanced BCE    | **Dice Loss** (tối ưu IoU) |

---

## Loss Functions

### 1. **Gốc (Balanced Binary Cross Entropy + Geometry)**

$$
\mathcal{L}_{cls} = -\frac{1}{N}\sum_{i\in\mathcal{Y}^*}\Big[\beta y_i\log\hat{y}_i + (1-\beta)(1-y_i)\log(1-\hat{y}_i)\Big]
$$

 **Trong đó:**
- `i` — chỉ số pixel trong ảnh đầu ra.  
- `yᵢ ∈ {0,1}` — nhãn thật tại pixel `i` (`1` = text, `0` = background).  
- `ŷᵢ` — xác suất dự đoán pixel `i` là text (đầu ra của sigmoid).  
- `𝒴*` — tập tất cả pixel hợp lệ (loại bỏ vùng không chắc chắn hoặc bị mask).  
- `N` — số lượng pixel hợp lệ trong batch (`|𝒴*|`).  
- `β` — hệ số cân bằng giữa vùng dương và âm, tính theo:
  $$ 
  \beta = \frac{N_-}{N}
  $$
  trong đó `N₋` là số pixel nền (background).  
  → Giúp tránh bias khi nền chiếm số lượng lớn hơn chữ.

$$
\mathcal{L}_{geo} = \frac{1}{N_+}\sum_{j\in\mathcal{Y}^*_+}\Big(\|\hat{R}_j - R^*_j\|_1 + 1 - \cos(\hat{\theta}_j - \theta^*_j)\Big)
$$

**Trong đó:**
- `N₊` — số lượng pixel dương (thuộc vùng text).  
- `𝒴*₊` — tập pixel dương hợp lệ.  
- `R*ⱼ = (d₁*, d₂*, d₃*, d₄*)` — 4 khoảng cách từ pixel `j` tới 4 cạnh của hộp thật (top, right, bottom, left).  
- `Ŕⱼ = (d̂₁, d̂₂, d̂₃, d̂₄)` — 4 khoảng cách dự đoán.  
- `θ*ⱼ`, `θ̂ⱼ` — góc quay thật và góc quay dự đoán của bounding box.  
- `‖Ŕⱼ - R*ⱼ‖₁` — sai số L1 giữa 4 cạnh.  
- `1 - cos(θ̂ⱼ - θ*ⱼ)` — sai số góc quay.  

$$
\mathcal{L} = \mathcal{L}_{cls} + 10 \cdot \mathcal{L}_{geo}
$$

> $\beta$: cân bằng pos/neg | Chỉ tính trên pixel hợp lệ

---

### 2. **Cải tiến (Dice + Geometry)**

$$
\mathcal{L}_{dice} = 1 - \frac{2\sum \hat{y}_i y_i + \epsilon}{\sum \hat{y}_i + \sum y_i + \epsilon}
\quad\longrightarrow\quad
\text{tối ưu IoU trực tiếp}
$$

$$
\mathcal{L} = \mathcal{L}_{dice} + 10 \cdot \mathcal{L}_{geo}
$$

> **Không cần cân bằng** | **Ổn định với text nhỏ**

---

## Kết quả (ICDAR 2015, 1000 epoch)

| Model       | Recall | Prec. | **F-score** |
|-------------|--------|-------|-------------|
| Original (BCE Loss)   | 72.75  | 80.46 | 76.41       |
| **Ours + Dice Loss**    | **80.3** | **76.55** | **78.41** |
| **Ours + (Dice + BCE loss)** | **79.54** | **78.29** | **78.91** |
---

## Tham khảo
- [EAST Paper](https://arxiv.org/abs/1704.03155)  
- Code tham khảo: [yakhyo/east-pytorch](https://github.com/yakhyo/east-pytorch)

---
