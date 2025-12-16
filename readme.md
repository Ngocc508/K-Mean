# 📊 Interactive K-Means Clustering Demo

> Ứng dụng mô phỏng trực quan thuật toán phân cụm **K-Means** (Học máy không giám sát), cho phép người dùng quan sát từng bước hoạt động của thuật toán thông qua giao diện tương tác.

![Demo K-Means](images/demo_preview.png)
*(Bạn hãy thay ảnh chụp màn hình ứng dụng vào đây)*

## 📖 Giới thiệu

Dự án này được xây dựng bằng **Python**, sử dụng thư viện **Matplotlib** để vẽ đồ thị và tạo giao diện tương tác (GUI). 

Mục tiêu của ứng dụng là giúp người xem hiểu rõ cơ chế hoạt động bên trong của K-Means:
1.  Khởi tạo tâm cụm ngẫu nhiên.
2.  Gán nhãn cho các điểm dữ liệu (E-step).
3.  Cập nhật vị trí tâm cụm (M-step).
4.  Lặp lại cho đến khi hội tụ.

## ✨ Tính năng nổi bật

* **Trực quan hóa (Visualization):** Hiển thị rõ ràng các điểm dữ liệu, màu sắc phân cụm và vị trí các tâm cụm (Centroids - hình ngôi sao).
* **Tương tác từng bước (Step-by-step):** Nút **"Next Step"** giúp giáo viên/người xem theo dõi sự thay đổi của thuật toán qua từng vòng lặp.
* **Tự động kiểm tra hội tụ:** Thông báo khi thuật toán hoàn tất (Tâm cụm không còn thay đổi).
* **Code chuyên nghiệp:** Tách biệt hoàn toàn phần xử lý toán học (Logic) và phần hiển thị (App).
* **Hiệu năng cao:** Sử dụng `scipy` và `numpy` để tính toán ma trận khoảng cách cực nhanh.

## 🛠️ Yêu cầu hệ thống (Prerequisites)

Để chạy được dự án, bạn cần cài đặt Python và các thư viện sau:

* **Python 3.x**
* **NumPy:** Xử lý mảng và toán học.
* **Matplotlib:** Vẽ biểu đồ và tạo nút bấm.
* **SciPy:** Tính khoảng cách Euclidean tối ưu (Hàm `cdist`).

### Cài đặt thư viện

Mở terminal/cmd và chạy lệnh sau:

```bash
pip install numpy matplotlib scipy
(Lưu ý: Bắt buộc phải có scipy, nếu không sẽ báo lỗi ModuleNotFoundError)📂 Cấu trúc dự ánDự án được tổ chức theo mô hình Modularization:PlaintextKMeans_Demo/
├── kmeans_logic.py    # [MODEL] Chứa thuật toán lõi: Init, Predict, Update Centers
├── kmeans_app.py      # [VIEW] Chứa code giao diện, vẽ đồ thị, xử lý sự kiện nút bấm
├── README.md          # Tài liệu hướng dẫn
└── images/            # Thư mục chứa ảnh demo
🚀 Hướng dẫn chạy
- Đảm bảo 2 file kmeans_logic.py và kmeans_app.py nằm cùng một thư mục.
- Mở terminal tại thư mục đó.Chạy lệnh:Bashpython kmeans_app.py
Cách sử dụng:
- Bấm Next Step: Để thuật toán chạy 1 vòng lặp (Gán nhãn -> Cập nhật tâm).
- Bấm Reset: Để tạo dữ liệu mới và chạy lại từ đầu.
🧠 Giải thích thuật toán (Algorithm Logic)
Thuật toán trong kmeans_logic.py hoạt động theo quy trình chuẩn:
- Initialization: Chọn ngẫu nhiên $K$ điểm dữ liệu làm tâm cụm ban đầu (init_centers).
- Assignment (E-Step): Tính khoảng cách từ mỗi điểm $x_i$ đến tất cả các tâm $c_j$ bằng công thức
     Euclidean:$$d(x, c) = \sqrt{\sum (x_i - c_i)^2}$$
- Gán điểm đó vào cụm có tâm gần nhất (predict_labels).
Update (M-Step): Tính lại vị trí tâm mới bằng trung bình cộng (Mean) tọa độ của tất cả các điểm thuộc cụm đó (update_centers).
- Convergence Check: So sánh vị trí tâm mới và tâm cũ. Nếu sự thay đổi không đáng kể (nhỏ hơn ngưỡng $\epsilon$), thuật toán dừng lại (has_converged).