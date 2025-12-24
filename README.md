# 🎭 DynamicID: Identity-Preserved Expression Editing 🚀
### *(Phiên bản tối ưu hóa và vá lỗi thực chiến cho Modern Diffusers)*

[![Kaggle](https://img.shields.io/badge/Platform-Kaggle-blue?logo=kaggle)](https://www.kaggle.com/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green?logo=python)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%202.0%2B-orange?logo=pytorch)](https://pytorch.org/)

Dự án này là phiên bản nâng cấp của mô hình **DynamicID**, được tinh chỉnh để chạy ổn định trên các thư viện AI mới nhất. Chúng tôi tập trung vào việc giải quyết các xung đột về kích thước đặc trưng (Dimension Mismatch) và tối ưu hóa hiệu suất huấn luyện đa nhân GPU.

---

## 🌟 1. Nguồn gốc & Mục tiêu
Dự án được phát triển dựa trên nghiên cứu **"DynamicID: Identity-Preserved Expression Editing"**. Công nghệ này giải quyết bài toán hóc búa trong AI: **Thay đổi biểu cảm khuôn mặt cực đoan (như cười to, khóc) mà không làm biến đổi các nét đặc trưng nhận dạng của người đó.** Hệ thống đảm bảo rằng dù biểu cảm thay đổi thế nào, người xem vẫn nhận ra chính xác nhân vật trong ảnh gốc.

---

## 🔄 2. Luồng xử lý chi tiết (Processing Flow)

Quy trình hoạt động của mô hình được chia thành 2 giai đoạn cốt lõi bám sát kiến trúc mạng thần kinh:



### Giai đoạn 1: Neo giữ danh tính (Identity Anchoring Stage - SAA)
1.  **Trích xuất đặc trưng**: Hệ thống sử dụng `InsightFace` để lấy vector danh tính (Identity Embedding) 512 chiều từ ảnh nguồn.
2.  **Kích hoạt Semantic (SAA)**: Vector này đi qua bộ xử lý `SAAProcessor` (định nghĩa trong `attention.py`) để xác định các vùng "bất biến" trên mặt như cấu trúc xương, hốc mắt.
3.  **Nhúng vào UNet**: Các đặc trưng này được "neo" vào nhánh Cross-Attention của Stable Diffusion để bảo vệ danh tính nhân vật xuyên suốt quá trình khử nhiễu.

### Giai đoạn 2: Tái cấu hình biểu cảm (Expression Reconfiguration Stage - IMR)
1.  **Mô hình hóa chuyển động**: Bộ mã hóa IMR (trong `model.py`) nhận thông tin về biểu cảm mục tiêu từ văn bản (Prompt) hoặc ảnh tham chiếu.
2.  **Hợp nhất đặc trưng (Feature Fusion)**: Thực hiện phép toán kết hợp giữa danh tính đã neo và các vector chuyển động biểu cảm mới.
3.  **Dự đoán ID Tokens**: IMR dự đoán bộ 16 "Tokens danh tính ảo" mới đã được biến đổi để khớp với biểu cảm mục tiêu nhưng vẫn mang "mã gene" của người cũ.
4.  **Sinh ảnh**: Mô hình UNet giải mã bộ Tokens này thành hình ảnh biểu cảm hoàn chỉnh.

---

## 🚀 3. Các bản vá quan trọng (Technical Patches)

Phiên bản này khắc phục các lỗi chí mạng của bản gốc khi chạy trên môi trường thực tế:

* **Vá lỗi Diffusers v0.30+**: Chuyển đổi cơ chế nạp Attention sang dạng **Dictionary mapping**, giúp tương thích hoàn toàn với các phiên bản thư viện mới nhất hiện nay.
* **Đồng bộ hóa Dimension (1280 ➡️ 768)**: Tự động gọt (slicing) các vector đặc trưng từ CLIP ViT-H (1280 chiều) về chuẩn 768 chiều. Việc này giúp linh kiện đời mới khớp hoàn toàn với bộ khung Stable Diffusion v1.5 mà không bị crash.
* **Sửa lỗi LayerNorm 1536**: Ép các đặc trưng ghép nối (Identity + Motion) về đúng kích thước 1536 chiều, ngăn chặn lỗi "Dimension Mismatch" ở bước Feature Fusion.
* **Kỹ thuật Monkey Patch**: Sử dụng hàm vá lỗi trực tiếp (`robust_attention_forward`) để xử lý linh hoạt Tensor 3D/4D, loại bỏ lỗi `permute` khi huấn luyện đa GPU (Distributed Data Parallel).

---

## 📂 4. Cấu trúc mã nguồn
Dưới đây là danh sách các tệp tin cốt lõi của dự án:
* `model.py`: Kiến trúc mạng IMR và các lớp Attention đã vá lỗi.
* `pipeline.py`: Logic nạp mô hình và quy trình trích xuất khuôn mặt.
* `attention.py`: Bộ xử lý Semantic-Activated Attention (SAA).
* `train_IMR.py`: Script huấn luyện biểu cảm tích hợp bản vá Ultimate Patch.
* `requirements.txt`: Danh sách thư viện đồng bộ phiên bản chuẩn.

---

## 🛠️ 5. Hướng dẫn chạy trên Kaggle chi tiết

### Bước 1: Khởi tạo môi trường
1.  Tạo Notebook Kaggle mới.
2.  Vào mục **Settings** ➡️ **Accelerator** ➡️ Chọn **GPU T4 x2**.
3.  Bật **Internet On**.
4.  Cài đặt thư viện:
    ```bash
    pip install -r requirements.txt
    ```

### Bước 2: Chuẩn bị dữ liệu & Cache
Tạo bộ nhớ đệm đặc trưng để tăng tốc huấn luyện:
```bash
!accelerate launch create_IMR_cache.py \
    --data_root_path "./dataset/base_image_dataset/0" \
    --output_dir "./dataset/cache"