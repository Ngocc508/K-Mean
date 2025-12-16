import numpy as np
from scipy.spatial.distance import cdist

def init_centers(X, n_cluster):
    """Khởi tạo tâm cụm ngẫu nhiên từ dữ liệu"""
    # Chọn ngẫu nhiên k chỉ số dòng
    indices = np.random.choice(X.shape[0], n_cluster, replace=False)
    return X[indices]

def predict_labels(X, centers):
    """Gán nhãn cho mỗi điểm dựa trên tâm gần nhất"""
    # Tính khoảng cách từ mỗi điểm đến các tâm
    D = cdist(X, centers, metric='euclidean')
    # Trả về chỉ số của tâm gần nhất (argmin theo hàng)
    return np.argmin(D, axis=1)

def update_centers(X, labels, n_cluster):
    """Cập nhật vị trí tâm cụm mới bằng trung bình cộng"""
    centers = np.zeros((n_cluster, X.shape[1]))
    for k in range(n_cluster):
        # Lấy tất cả các điểm thuộc cụm k
        Xk = X[labels == k, :]
        
        if len(Xk) > 0:
            # Tâm mới = trung bình cộng các điểm
            centers[k, :] = np.mean(Xk, axis=0)
        else:
            # Nếu cụm rỗng (không có điểm nào), chọn ngẫu nhiên 1 điểm làm tâm mới
            # để thuật toán không bị lỗi
            centers[k, :] = X[np.random.choice(X.shape[0], 1), :]
            
    return centers

def has_converged(centers, new_centers):
    """Kiểm tra hội tụ (Tâm không thay đổi đáng kể)"""
    return np.allclose(centers, new_centers, atol=1e-4)