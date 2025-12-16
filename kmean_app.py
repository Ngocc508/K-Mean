import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

# Import các hàm toán học từ file bên cạnh
import kmean_logic as logic

class KMeansDemoApp:
    def __init__(self):
        # 1. KHỞI TẠO DỮ LIỆU GIẢ LẬP
        self.n_cluster = 3
        self.n_samples = 500
        self.X = self.generate_data()
        
        # Các biến trạng thái thuật toán
        self.centers = None
        self.labels = None
        self.iteration = 0
        self.is_converged = False

        # 2. THIẾT LẬP GIAO DIỆN (MATPLOTLIB)
        self.fig, self.ax = plt.subplots(figsize=(10, 7))
        plt.subplots_adjust(bottom=0.2) # Chừa chỗ cho nút bấm
        
        self.ax.set_title("Demo K-Means Clustering")
        
        # Khởi tạo thuật toán lần đầu
        self.reset_algorithm(None)

        # 3. TẠO NÚT BẤM
        # Nút Next
        ax_next = plt.axes([0.7, 0.05, 0.1, 0.075])
        self.btn_next = Button(ax_next, 'Next Step', color='#4CAF50', hovercolor='#45a049')
        self.btn_next.on_clicked(self.next_step)
        
        # Nút Reset
        ax_reset = plt.axes([0.5, 0.05, 0.1, 0.075])
        self.btn_reset = Button(ax_reset, 'Reset', color='#2196F3', hovercolor='#0b7dda')
        self.btn_reset.on_clicked(self.reset_algorithm)
        
        print("Ứng dụng đã khởi chạy...")
        plt.show()

    def generate_data(self):
        """Tạo 3 cụm dữ liệu ngẫu nhiên"""
        means = [[2, 2], [8, 3], [3, 6]]
        cov = [[1, 0], [0, 1]]
        np.random.seed(42)
        X0 = np.random.multivariate_normal(means[0], cov, self.n_samples)
        X1 = np.random.multivariate_normal(means[1], cov, self.n_samples)
        X2 = np.random.multivariate_normal(means[2], cov, self.n_samples)
        return np.concatenate((X0, X1, X2), axis=0)

    def reset_algorithm(self, event):
        """Khởi động lại thuật toán"""
        # Gọi hàm từ file logic
        self.centers = logic.init_centers(self.X, self.n_cluster)
        
        self.labels = np.zeros(self.X.shape[0])
        self.iteration = 0
        self.is_converged = False
        
        self.ax.set_title("Trạng thái: Khởi tạo (Iteration 0)")
        self.draw_plot()

    def next_step(self, event):
        """Thực hiện 1 bước lặp"""
        if self.is_converged:
            print("Thuật toán đã hội tụ. Vui lòng bấm Reset để chạy lại.")
            return

        # Bước 1: Gán nhãn (E-step)
        self.labels = logic.predict_labels(self.X, self.centers)
        
        # Bước 2: Cập nhật tâm (M-step)
        new_centers = logic.update_centers(self.X, self.labels, self.n_cluster)
        
        # Kiểm tra hội tụ
        if logic.has_converged(self.centers, new_centers):
            self.is_converged = True
            self.ax.set_title(f"HOÀN THÀNH! Hội tụ sau {self.iteration} bước")
        else:
            self.centers = new_centers
            self.iteration += 1
            self.ax.set_title(f"Đang chạy... Iteration: {self.iteration}")

        self.draw_plot()

    def draw_plot(self):
        """Vẽ biểu đồ"""
        self.ax.clear()
        colors = ['#FF9999', '#99FF99', '#9999FF', 'c', 'm', 'y']
        
        # Vẽ các điểm dữ liệu
        if self.iteration == 0 and not self.is_converged:
            # Chưa phân cụm: màu xám
            self.ax.scatter(self.X[:, 0], self.X[:, 1], c='lightgray', marker='.', s=30, alpha=0.6)
        else:
            # Đã phân cụm: tô màu theo cụm
            for i in range(self.n_cluster):
                data = self.X[self.labels == i]
                self.ax.scatter(data[:, 0], data[:, 1], c=colors[i], marker='.', s=30, alpha=0.6, label=f'Cluster {i}')

        # Vẽ tâm cụm (Centroids)
        for i in range(self.n_cluster):
            self.ax.scatter(self.centers[i, 0], self.centers[i, 1], 
                            c='black', marker='*', s=300, edgecolor='yellow', linewidth=2, zorder=10)
            self.ax.text(self.centers[i, 0], self.centers[i, 1]+0.3, f"Center {i}", 
                         fontsize=10, fontweight='bold', color='black')

        self.ax.set_xlabel('Feature 1')
        self.ax.set_ylabel('Feature 2')
        self.ax.legend(loc='upper right')
        self.ax.grid(True, linestyle='--', alpha=0.3)
        self.fig.canvas.draw()

if __name__ == "__main__":
    app = KMeansDemoApp()