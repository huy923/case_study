# Báo Cáo Case Study: Decision Tree và Random Forest

## Mục Lục
1. [Giới Thiệu](#giới-thiệu)
2. [Bài Toán 1: Dự Đoán Bệnh Tiểu Đường](#bài-toán-1-dự-đoán-bệnh-tiểu-đường)
3. [Bài Toán 2: Dự Đoán Điểm Số Học Sinh](#bài-toán-2-dự-đoán-điểm-số-học-sinh)
4. [Hướng Dẫn Viết Báo Cáo](#hướng-dẫn-viết-báo-cáo)

---

## Giới Thiệu

### Tổng Quan Về Dự Án
Case study này bao gồm hai bài toán học máy sử dụng hai thuật toán phổ biến:
- **Decision Tree (Cây Quyết Định)**
- **Random Forest (Rừng Ngẫu Nhiên)**

**Mục tiêu chính:**
- Hiểu rõ cách hoạt động của Decision Tree và Random Forest
- Thực hành xây dựng, huấn luyện và tối ưu các mô hình này
- Áp dụng kỹ thuật Grid Search để tìm siêu tham số tối ưu
- Phân tích tầm quan trọng của các đặc trưng (Feature Importances)
- Đánh giá chất lượng mô hình bằng các độ đo phù hợp

---

## Bài Toán 1: Dự Đoán Bệnh Tiểu Đường

### 1.1. Định Nghĩa Bài Toán

**Loại bài toán:** Phân loại nhị phân (Binary Classification)

**Mục tiêu:** Dự đoán nguy cơ mắc bệnh tiểu đường ở giai đoạn đầu dựa trên các dấu hiệu và triệu chứng của bệnh nhân

**Đầu vào (Features):** Các thuộc tính của bệnh nhân:
- Dạng binary: Có/Không (Yes/No) cho các triệu chứng
- Dạng numeric: Độ tuổi (Age) và các chỉ số y tế khác

**Đầu ra (Target):** 
- Positive (1): Mắc bệnh tiểu đường
- Negative (-1): Không mắc bệnh tiểu đường

**Dữ liệu gốc:** Năm từ trang web UCI Machine Learning Repository

### 1.2. Các Bước Thực Hiện

#### 1.2.1. Khám Phá Dữ Liệu (Exploratory Data Analysis - EDA)

**Nội dung cần trình bày:**

1. **Tải và kiểm tra dữ liệu:**
   - Kích thước dataset (số dòng, số cột)
   - Kiểu dữ liệu của từng cột
   - Các thống kê cơ bản (mean, std, min, max, ...)
   
2. **Kiểm tra dữ liệu thiếu (Missing Values):**
   - Có bao nhiêu giá trị thiếu trong mỗi cột
   - Cách xử lý (xóa, điền giá trị, ...)

3. **Phân tích phân phối lớp (Class Distribution):**
   - Số lượng mẫu Positive vs Negative
   - Tỷ lệ phân phối lớp
   - Có bị mất cân bằng lớp không?

4. **Visualize dữ liệu:**
   - Vẽ biểu đồ phân phối các đặc trưng
   - Vẽ biểu đồ quan hệ giữa các đặc trưng và target

#### 1.2.2. Xử Lý và Chuyển Đổi Dữ Liệu (Data Preprocessing)

**Nội dung cần trình bày:**

1. **Mã hóa dữ liệu categorical:**
   - Giải thích tại sao cần mã hóa
   - Phương pháp mã hóa sử dụng (Label Encoding, One-Hot Encoding, ...)
   - Ánh xạ giá trị:
     - Gender: Male → 1, Female → 0
     - Class: Positive → 1, Negative → -1
     - Các triệu chứng: Yes → 1, No → 0

2. **Chuẩn hóa dữ liệu (Normalization/Standardization):**
   - Sử dụng StandardScaler
   - Giải thích tại sao chuẩn hóa quan trọng
   - Kết quả sau chuẩn hóa

3. **Chia tập dữ liệu:**
   - Tỷ lệ chia (80:20 hoặc 70:30)
   - Sử dụng random_state để đảm bảo tái tạo lại kết quả
   - Kích thước tập train và test

#### 1.2.3. Xây Dựng Mô Hình Baseline

**Decision Tree Baseline:**

```
1. Khởi tạo DecisionTreeClassifier với các tham số mặc định
2. Huấn luyện mô hình trên tập train
3. Dự đoán trên tập test
4. Tính toán các độ đo:
   - Accuracy (Độ chính xác)
   - Precision (Độ chính xác dương)
   - Recall (Độ phủ)
   - F1-Score (Trung bình điều hòa)
   - Confusion Matrix (Ma trận nhầm lẫn)
5. Giải thích kết quả
```

**Random Forest Baseline:**
- Thực hiện tương tự như Decision Tree
- So sánh kết quả giữa hai mô hình

**Cần giải thích:**
- Confusion Matrix có 4 phần tử nào?
- True Positive (TP), False Positive (FP), True Negative (TN), False Negative (FN)
- Ý nghĩa của từng phần tử
- Tại sao từng độ đo lại quan trọng?

#### 1.2.4. Tìm Kiếm Siêu Tham Số (Hyperparameter Tuning)

**Decision Tree - Các siêu tham số cần tối ưu:**

1. **max_depth** (Độ sâu tối đa của cây)
   - Ý nghĩa: Kiểm soát độ phức tạp của cây
   - Giá trị nhỏ → Underfitting
   - Giá trị lớn → Overfitting
   - Khoảng giá trị: [2, 3, 5, 7, 10, 20]

2. **min_samples_leaf** (Số mẫu tối thiểu tại lá)
   - Ý nghĩa: Kiểm soát số lượng mẫu tối thiểu để tạo lá
   - Giá trị lớn → Cây đơn giản hơn → Underfitting
   - Giá trị nhỏ → Cây phức tạp hơn → Overfitting
   - Khoảng giá trị: [5, 10, 20, 50, 100]

3. **criterion** (Tiêu chí phân chia)
   - Ý nghĩa: Cách đo lường chất lượng phân chia
   - Giá trị: ["gini", "entropy"]
   - Gini: Đo độ tinh khiết dựa trên chỉ số Gini
   - Entropy: Đo độ tinh khiết dựa trên thông tin Entropy

**Quá trình Grid Search:**
- Tìm tất cả các kết hợp tham số
- Cross-validation (5-fold)
- Chọn tham số cho kết quả F1-Score cao nhất
- In ra best_params_ và best_score_

**Random Forest - Các siêu tham số cần tối ưu:**

1. **n_estimators** (Số lượng cây)
   - Ý nghĩa: Số lượng cây quyết định trong rừng
   - Giá trị: [20, 30, 40, 50, 75, 100, 150]
   - Tăng n_estimators thường cải thiện hiệu suất nhưng tăng thời gian tính toán

2. **max_depth** (Độ sâu tối đa)
   - Tương tự Decision Tree
   - Khoảng giá trị: [3, 11, 15, 24, 27]

3. **min_samples_leaf** (Số mẫu tối thiểu tại lá)
   - Tương tự Decision Tree
   - Khoảng giá trị: [1, 5, 7, 9, 15, 24]

4. **max_features** (Số lượng đặc trưng xem xét)
   - Ý nghĩa: Số đặc trưng ngẫu nhiên xem xét khi tìm phân chia
   - Giảm max_features → Tăng đa dạng giữa các cây → Giảm overfitting
   - Khoảng giá trị: [4, 6, 10, 16]

**Nội dung cần trình bày:**
- Giải thích từng siêu tham số
- Lý do chọn khoảng giá trị
- Kết quả Grid Search (Best parameters, Best CV score)
- Biểu đồ Validation Curve cho từng tham số quan trọng

#### 1.2.5. Đánh Giá Mô Hình Tối Ưu

**Nội dung cần trình bày:**

1. **Hiệu suất trên tập Train:**
   - Accuracy, Precision, Recall, F1-Score
   - Confusion Matrix

2. **Hiệu suất trên tập Test:**
   - Accuracy, Precision, Recall, F1-Score
   - Confusion Matrix

3. **So sánh Train vs Test:**
   - Có dấu hiệu overfitting?
   - Có dấu hiệu underfitting?
   - Mô hình cân bằng như thế nào?

4. **Classification Report:**
   - In chi tiết báo cáo phân loại từ scikit-learn

#### 1.2.6. Phân Tích Tầm Quan Trọng Của Đặc Trưng (Feature Importance)

**Nội dung cần trình bày:**

1. **Khái niệm Feature Importance:**
   - Tầm quan trọng của mỗi đặc trưng trong mô hình
   - Được tính dựa trên mức giảm không thuần khiết (Impurity Decrease)

2. **Vẽ biểu đồ:**
   - Bar chart hiển thị tầm quan trọng của từng đặc trưng
   - Sắp xếp từ cao đến thấp

3. **Nhận xét:**
   - Đặc trưng nào quan trọng nhất?
   - Đặc trưng nào ít quan trọng?
   - Giải thích tại sao các đặc trưng này quan trọng

4. **So sánh:**
   - Feature Importance của Decision Tree vs Random Forest

#### 1.2.7. Lựa Chọn Đặc Trưng (Feature Selection)

**Nội dung cần trình bày:**

1. **Phép thử:**
   - Loại bỏ dần các đặc trưng có độ quan trọng thấp
   - Huấn luyện lại mô hình
   - Đo lường hiệu suất

2. **Vẽ biểu đồ:**
   - X-axis: Số lượng đặc trưng
   - Y-axis: F1-Score
   - Vẽ hai đường: Train F1-Score và Test F1-Score

3. **Nhận xét:**
   - F1-Score thay đổi như thế nào?
   - Loại bỏ bao nhiêu đặc trưng là tối ưu?
   - Tương quan giữa số lượng đặc trưng và hiệu suất

#### 1.2.8. Kết Luận Bài Toán 1

**Nội dung cần trình bày:**

1. **So sánh Decision Tree vs Random Forest:**
   - Điểm mạnh của mỗi mô hình
   - Điểm yếu của mỗi mô hình
   - Mô hình nào phù hợp hơn?

2. **Kết quả tốt nhất:**
   - Mô hình: DT hay RF?
   - Siêu tham số tối ưu
   - Hiệu suất (Accuracy, Precision, Recall, F1-Score)

3. **Các vấn đề gặp phải:**
   - Overfitting hay Underfitting?
   - Cách giải quyết

4. **Đề xuất cải thiện:**
   - Cơn đường dữ liệu
   - Thêm các đặc trưng mới
   - Thử các thuật toán khác

---

## Bài Toán 2: Dự Đoán Điểm Số Học Sinh

### 2.1. Định Nghĩa Bài Toán

**Loại bài toán:** Hồi Quy (Regression)

**Mục tiêu:** Dự đoán điểm số cuối cùng (G3) của học sinh dựa trên các thông tin cá nhân, học tập và môi trường sống

**Dữ liệu gốc:** 
- Tải từ: https://archive.ics.uci.edu/dataset/320/student+performance
- Giải nén file 'student.zip'
- Hợp nhất hai file: 'student-mat.csv' (toán) và 'student-por.csv' (tiếng Bồ Đào Nha)
- Tạo file 'student.csv' chứa dữ liệu hợp nhất

**Đầu vào (Features):** Các thuộc tính của học sinh:
- Thông tin cá nhân: age, sex, address, ...
- Thông tin học tập: study time, past failures, ...
- Thông tin gia đình: family size, parent education, ...
- Thông tin xã hội: free time, going out, ...
- Sử dụng: Numeric, Binary, Categorical

**Đầu ra (Target):**
- G3: Điểm số cuối cùng (0-20 điểm)

### 2.2. Các Bước Thực Hiện (Tương tự Bài Toán 1)

#### 2.2.1. Tải và Xử Lý Dữ Liệu

**Nội dung cần trình bày:**

1. **Tải dữ liệu:**
   - Tải file 'student-mat.csv' và 'student-por.csv'
   - Hợp nhất hai file (merge)
   - Lưu thành 'student.csv'

2. **Khám phá dữ liệu:**
   - Kích thước dataset
   - Kiểu dữ liệu của từng cột
   - Các thống kê cơ bản
   - Phân tích phân phối của G3

3. **Xử lý dữ liệu:**
   - Mã hóa dữ liệu categorical
   - Chuẩn hóa dữ liệu (Standardization)
   - Kiểm tra giá trị thiếu

#### 2.2.2. Xây Dựng Mô Hình Baseline

**Decision Tree Regression vs Random Forest Regression:**
- Sử dụng DecisionTreeRegressor và RandomForestRegressor
- Khác với Classification ở các độ đo đánh giá

**Độ đo đánh giá cho Regression:**

1. **Mean Absolute Error (MAE):**
   $$MAE = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|$$
   - Ý nghĩa: Sai số tuyệt đối trung bình
   - Đơn vị: Tương tự target (điểm score)

2. **Mean Squared Error (MSE):**
   $$MSE = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
   - Ý nghĩa: Bình phương sai số trung bình
   - Nhạy cảm với lỗi lớn

3. **Root Mean Squared Error (RMSE):**
   $$RMSE = \sqrt{MSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$
   - Ý nghĩa: Căn bậc hai MSE
   - Đơn vị: Tương tự target

4. **R² Score (Coefficient of Determination):**
   $$R^2 = 1 - \frac{SS_{res}}{SS_{tot}}$$
   - Ý nghĩa: Tỷ lệ phương sai được giải thích
   - Điểm số từ 0 đến 1
   - Giá trị 1 → Dự đoán hoàn hảo

#### 2.2.3. Tìm Kiếm Siêu Tham Số

**Tương tự Bài Toán 1:**
- Grid Search cho Decision Tree Regression
- Grid Search cho Random Forest Regression
- Su dụng cross-validation

**Độ đo để so sánh:**
- Sử dụng R² hoặc MAE thay vì F1-Score

#### 2.2.4. Đánh Giá Mô Hình Tối Ưu

**Nội dung cần trình bày:**

1. **Hiệu suất trên tập Train:**
   - MAE, MSE, RMSE, R²

2. **Hiệu suất trên tập Test:**
   - MAE, MSE, RMSE, R²

3. **Vẽ biểu đồ:**
   - Thực tế vs Dự đoán (scatter plot)
   - Phân phối của residuals (lỗi)

#### 2.2.5. Phân Tích Tầm Quan Trọng Của Đặc Trưng

**Nội dung cần trình bày:**
- Feature Importance cho cả hai mô hình
- Đặc trưng nào ảnh hưởng nhất đến điểm số?
- Biểu đồ bar chart

#### 2.2.6. Lựa Chọn Đặc Trưng

**Nội dung cần trình bày:**
- Loại bỏ dần các đặc trưng không quan trọng
- Vẽ biểu đồ: Số đặc trưng vs R² Score
- Xác định số lượng đặc trưng tối ưu

#### 2.2.7. Kết Luận Bài Toán 2

**Nội dung cần trình bày:**
- So sánh Decision Tree Regression vs Random Forest Regression
- Mô hình nào tốt hơn?
- Kết quả tốt nhất
- Các vấn đề gặp phải
- Đề xuất cải thiện

---

## Hướng Dẫn Viết Báo Cáo

### Cấu Trúc Chung

```
1. LỜI NÓI ĐẦU
   - Mục tiêu case study
   - Tầm quan trọng của bài toán

2. PHẦN 1: DỰ ĐOÁN BỆNH TIỂU ĐƯỜNG (60%)
   2.1. Giới thiệu bài toán
   2.2. Khám phá dữ liệu
   2.3. Xử lý dữ liệu
   2.4. Mô hình Baseline
   2.5. Grid Search - Decision Tree
   2.6. Grid Search - Random Forest
   2.7. So sánh và phân tích
   2.8. Kết luận

3. PHẦN 2: DỰ ĐOÁN ĐIỂM SỐ HỌC SINH (40%)
   3.1. Giới thiệu bài toán
   3.2. Khám phá dữ liệu
   3.3. Xử lý dữ liệu
   3.4. Mô hình Baseline
   3.5. Grid Search - Decision Tree Regression
   3.6. Grid Search - Random Forest Regression
   3.7. So sánh và phân tích
   3.8. Kết luận

4. KẾT LUẬN CHUNG
   - Tóm tắt kết quả quan trọng
   - Học hỏi từ hai bài toán
   - Hướng phát triển tiếp theo

5. TÀI LIỆU THAM KHẢO
```

### Hướng Dẫn Viết Chi Tiết

#### 1. Lời Nói Đầu (1-2 trang)

**Nội dung:**
- Decision Tree là gì? Ưu nhược điểm?
- Random Forest là gì? Ưu nhược điểm?
- Tại sao hai thuật toán
- Tập trung vào hai bài toán: classification và regression
- Mục tiêu học tập

#### 2. Khám Phá Dữ Liệu (2-3 trang/bài toán)

**Cần có:**
- Bảng thống kê mô tả (describe)
- Biểu đồ phân phối lớp (Class Distribution)
- Biểu đồ heatmap tương quan (Correlation Matrix)
- Bảng tóm tắt (summary statistics)

**Viết:**
- "Dataset chứa X dòng và Y cột..."
- "Các đặc trưng bao gồm..."
- "Giá trị thiếu: Z"
- "Phân phối lớp: A% Positive, B% Negative"

#### 3. Xử Lý Dữ Liệu (1-2 trang/bài toán)

**Cần giải thích:**
- Tại sao mã hóa dữ liệu categorical?
- Phương pháp mã hóa sử dụng
- Bảng ánh xạ giá trị
- Tại sao chuẩn hóa?
- Công thức StandardScaler
- Kích thước tập train/test

#### 4. Mô Hình Baseline (2-3 trang/bài toán)

**Nội dung:**
- Mô tả quá trình training
- Kết quả: Bảng độ đo
- Confusion Matrix (Classification) hoặc Residuals plot (Regression)
- Giải thích kết quả
- Nhận xét: Có vấn đề gì?

**Ví dụ:**
```
Bảng 1.1: Kết quả Decision Tree Baseline (Classification)
┌───────────────┬──────────────────┐
│ Độ Đo         │ Giá Trị           │
├───────────────┼──────────────────┤
│ Accuracy      │ 0.8523 (85.23%)   │
│ Precision     │ 0.8234           │
│ Recall        │ 0.8901           │
│ F1-Score      │ 0.8559           │
└───────────────┴──────────────────┘

Confusion Matrix:
┌─────┬────────┬────────┐
│     │ Pos    │ Neg    │
├─────┼────────┼────────┤
│ Pos │ 142    │ 18     │
│ Neg │ 22     │ 178    │
└─────┴────────┴────────┘

Giải thích:
- True Positive (TP) = 142: Dự đoán đúng mắc bệnh (142 mẫu)
- False Positive (FP) = 18: Dự đoán sai mắc bệnh (18 mẫu không mắc nhưng dự đoán là mắc)
- Chi chí cao cho thấy mô hình hoạt động tương đối tốt...
```

#### 5. Grid Search - Tìm Kiếm Siêu Tham Số (3-4 trang/mô hình)

**Nội dung:**

1. **Giới thiệu kỹ thuật Grid Search:**
   - Khái niệm
   - Quy trình
   - Tại sao sử dụng cross-validation?

2. **Siêu tham số được tối ưu:**
   - Liệt kê từng tham số
   - Khoảng giá trị
   - Giải thích ý nghĩa

3. **Quá trình tìm kiếm:**
   - Phương pháp: Grid Search + 5-fold CV
   - Độ đo: F1-Score (Classification) hoặc R² (Regression)
   - Số lần huấn luyện

4. **Kết quả:**
   - Best parameters
   - Best CV score
   - Bảng Top 5 kết quả tốt nhất

5. **Visualize Validation Curve:**
   - Vẽ biểu đồ cho từng tham số quan trọng
   - X-axis: Giá trị tham số
   - Y-axis: CV score
   - Đánh dấu best value
   - Giải thích biểu đồ (underfitting vs overfitting)

#### 6. Đánh Giá Mô Hình Tối Ưu (2-3 trang/mô hình)

**Nội dung:**

1. **Hiệu suất trên tập Train:**
   - Bảng độ đo
   - Confusion Matrix / Residuals
   
2. **Hiệu suất trên tập Test:**
   - Bảng độ đo
   - Confusion Matrix / Residuals

3. **So sánh Train vs Test:**
   - Tính hiệu số (Train - Test)
   - Nhận xét: Có overfitting?
   - Nếu có, mức độ nào?

4. **Classification Report:**
   - Bảng chi tiết precision/recall/f1 cho mỗi lớp

**Ví dụ Table:**
```
Bảng 1.3: So sánh Decision Tree Optimal trên Train và Test

┌────────────┬────────────┬────────────┬──────────┐
│ Độ Đo      │ Train      │ Test       │ Chênh    │
├────────────┼────────────┼────────────┼──────────┤
│ Accuracy   │ 0.9234     │ 0.8956     │ 0.0278   │
│ Precision  │ 0.9105     │ 0.8834     │ 0.0271   │
│ Recall     │ 0.9378     │ 0.9089     │ 0.0289   │
│ F1-Score   │ 0.9240     │ 0.8961     │ 0.0279   │
└────────────┴────────────┴────────────┴──────────┘

Nhận xét:
- Hiệu suất trên train cao hơn test không giảm đột ngột
- Chênh lệch khoảng 2.8%, nằm trong mức chấp nhận được
- Mô hình có khả năng tổng quát hóa tốt, không bị overfitting nặng
```

#### 7. Feature Importance (2-3 trang/mô hình)

**Nội dung:**

1. **Khái niệm Feature Importance:**
   - Định nghĩa
   - Cách tính
   - Ý nghĩa

2. **Biểu đồ Bar Chart:**
   - Top 10 features
   - Sắp xếp từ cao đến thấp

3. **Giải thích:**
   - Feature nào quan trọng nhất? Tại sao?
   - Features ít quan trọng?
   - So sánh DT vs RF

4. **Nhận xét:**
   - "Đặc trưng X chiếm Y% tầm quan trọng, cho thấy..."
   - "Các đặc trưng Z, W có tầm quan trọng thấp..."

#### 8. Lựa Chọn Đặc Trưng (2 trang/mô hình)

**Nội dung:**

1. **Phương pháp:**
   - Loại bỏ dần từ ít quan trọng đến quan trọng
   - Tính lại độ đo
   - Vẽ biểu đồ

2. **Biểu đồ Trend:**
   - X: Số lượng đặc trưng còn lại
   - Y: F1-Score (Classification) hoặc R² (Regression)
   - Vẽ 2 đường: Train và Test

3. **Phân tích:**
   - Độ đo thay đổi như thế nào?
   - Có điểm tối ưu?
   - Nên giữ lại bao nhiêu đặc trưng?

4. **Kết luận:**
   - "Loại bỏ X đặc trưng ít quan trọng..."
   - "Vẫn duy trì Y% hiệu suất nhưng giảm độ phức tạp..."

#### 9. So Sánh DT vs RF (2-3 trang/bài toán)

**Nội dung:**

1. **Bảng so sánh toàn diện:**

```
Bảng 1.4: So sánh Decision Tree vs Random Forest

┌────────────────────┬─────────────┬─────────────┐
│ Tiêu Chí           │ Decision    │ Random      │
│                    │ Tree        │ Forest      │
├────────────────────┼─────────────┼─────────────┤
│ Test Accuracy      │ 0.8956      │ 0.9123      │
│ Test Precision     │ 0.8834      │ 0.9034      │
│ Test Recall        │ 0.9089      │ 0.9234      │
│ Test F1-Score      │ 0.8961      │ 0.9134      │
│ Thời gian Train    │ 0.05s       │ 0.23s       │
│ Thời gian Predict  │ 0.01s       │ 0.05s       │
└────────────────────┴─────────────┴─────────────┘
```

2. **Ưu điểm:**
   - Decision Tree: Đơn giản, nhanh, dễ hiểu
   - Random Forest: Chính xác hơn, ít overfitting

3. **Nhược điểm:**
   - Decision Tree: Dễ bị overfitting
   - Random Forest: Chậm hơn, khó diễn giải

4. **Lựa chọn:**
   - Nên dùng mô hình nào? Tại sao?
   - Trường hợp nào dùng DT?
   - Trường hợp nào dùng RF?

#### 10. Kết Luận (1-2 trang/bài toán)

**Nội dung:**

1. **Tóm tắt quá trình:**
   - Bài toán được giải quyết như thế nào?
   - Kết quả chính

2. **Bài học chính:**
   - Gì quan trọng nhất?
   - Những khó khăn gặp phải?
   - Cách giải quyết

3. **Hiệu suất cuối cùng:**
   - Mô hình tốt nhất
   - Hiệu suất tốt nhất
   - Có thể cải thiện thêm không?

4. **Đề xuất cải thiện:**
   - Thu thập thêm dữ liệu
   - Thêm đặc trưng mới
   - Thử thuật toán khác
   - Tuning thêm

---

## Lời Khuyên Viết Báo Cáo

### 1. Hình Ảnh và Biểu Đồ
- **Mỗi biểu đồ cần:**
  - Tiêu đề rõ ràng
  - Nhãn trục X, Y
  - Legend (nếu có nhiều đường)
  - Grid để dễ đọc

- **Số lượng:** 15-20 biểu đồ/bài toán

### 2. Bảng Dữ Liệu
- Mỗi bảng cần đánh số, tiêu đề
- Giải thích ý nghĩa bảng sau khi trình bày
- Định dạng rõ ràng, dễ đọc

### 3. Giải Thích Công Thức
- Khi sử dụng công thức, nên giải thích
- VD: Formula cho Accuracy, Precision, F1-Score
- Ý nghĩa từng thành phần

### 4. Kích Thước Báo Cáo
- **Mục tiêu:** 20-30 trang
- Bài toán 1: 12-15 trang
- Bài toán 2: 8-10 trang
- Phần mở đầu/kết luận: 2-3 trang

### 5. Cách Trình Bày Tốt
- Sử dụng heading cấp 1,2,3 rõ ràng
- Thụt đầu dòng cho mỗi đoạn
- Chia nhỏ thành từng mục
- Không để quá dài trong một mục

### 6. Kiểm Tra Lại
- ✓ Tất cả kết quả đều được giải thích
- ✓ Không có lỗi chính tả
- ✓ Biểu đồ rõ ràng, dễ hiểu
- ✓ Bảng có đánh số
- ✓ Kết luận rõ ràng
- ✓ Có tài liệu tham khảo

---

## Tài Liệu Tham Khảo

1. **Scikit-learn Documentation**
   - Decision Tree: https://scikit-learn.org/stable/modules/tree.html
   - Random Forest: https://scikit-learn.org/stable/modules/ensemble.html
   - GridSearchCV: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html

2. **Dataset Sources**
   - Early Stage Diabetes: https://archive.ics.uci.edu/dataset/529/
   - Student Performance: https://archive.ics.uci.edu/dataset/320/

3. **Machine Learning Books**
   - Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow

4. **Các Khái Niệm Liên Quan**
   - Overfitting vs Underfitting
   - Cross-Validation
   - Hyperparameter Tuning
   - Feature Selection

---

## Lưu Ý Quan Trọng

- ✓ Chạy toàn bộ code trước khi viết báo cáo
- ✓ Lưu tất cả output, biểu đồ
- ✓ Giải thích **tất cả** kết quả, không bỏ qua
- ✓ So sánh **cụ thể** giữa các mô hình
- ✓ Viết bằng **tiếng Việt chính tả chuẩn**
- ✓ Sử dụng ví dụ cụ thể từ dữ liệu thực
- ✓ Độ dài: **Càng dài càng chỉ ra sự cẩn thận và chi tiết**
