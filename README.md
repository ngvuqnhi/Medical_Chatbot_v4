# Medical Chatbot v4

## Giới thiệu

**Medical Chatbot v4** là hệ thống chatbot hỗ trợ tư vấn lâm sàng cơ bản. Hệ thống cho phép người dùng nhập triệu chứng bằng ngôn ngữ tự nhiên, sau đó chatbot nhận diện triệu chứng, dự đoán các bệnh có khả năng liên quan và phản hồi theo dạng hội thoại.

Dự án được xây dựng trong khuôn khổ môn **Trí tuệ nhân tạo** với đề tài:

> Xây dựng hệ thống Chatbot trong việc tư vấn lâm sàng

**Lưu ý:** Đây là sản phẩm học thuật/prototype, chỉ hỗ trợ tham khảo thông tin sức khỏe ban đầu. Hệ thống không thay thế bác sĩ, không dùng để chẩn đoán y khoa chính thức hoặc đưa ra quyết định điều trị.

## Thành viên thực hiện

- Võ Minh Khôi - 23133039
- Nguyễn Vũ Quỳnh Nhi - 23133050
- Phạm Thị Gia Nghi - 23133047

## Mục tiêu dự án

Dự án hướng đến các mục tiêu chính:

- Xây dựng chatbot có khả năng giao tiếp với người dùng thông qua giao diện web.
- Nhận diện triệu chứng từ câu nhập tự nhiên của người dùng.
- Chuyển đổi triệu chứng thành dạng dữ liệu phù hợp cho mô hình dự đoán.
- Dự đoán các bệnh có khả năng liên quan dựa trên triệu chứng.
- Cung cấp thông tin mô tả, nguyên nhân và hướng điều trị tham khảo cho một số bệnh.
- Gợi ý thêm triệu chứng tiếp theo khi thông tin đầu vào chưa đủ rõ.
- Quản lý phiên trò chuyện để ghi nhớ triệu chứng người dùng đã nhập trong cùng một phiên.

## Chức năng chính

### 1. Giao diện chatbot

Người dùng có thể truy cập giao diện web, nhập câu hỏi hoặc mô tả triệu chứng. Giao diện được xây dựng bằng HTML/CSS và kết nối với backend Flask.

### 2. Nhận diện ý định người dùng

Chatbot có thể xử lý một số nhóm ý định như:

- Chào hỏi
- Cảm ơn
- Xin lỗi
- Tạm biệt
- Hỏi thông tin chatbot
- Hỏi thông tin bệnh
- Hỏi nguyên nhân bệnh
- Hỏi phương pháp điều trị
- Dự đoán bệnh từ triệu chứng

### 3. Nhận diện triệu chứng

Hệ thống sử dụng xử lý ngôn ngữ tự nhiên để phân tích câu nhập của người dùng và tìm các triệu chứng tương ứng.

Ví dụ:

```text
I have a fever and cough
```

Có thể được nhận diện thành:

```text
fever, cough
```

Với câu mô tả gián tiếp như:

```text
I feel my entire body warm
```

Hệ thống có thể liên hệ với triệu chứng:

```text
fever
```

### 4. Dự đoán bệnh

Sau khi nhận diện triệu chứng, hệ thống chuyển triệu chứng thành vector đầu vào và dùng mô hình học máy để dự đoán bệnh. Mô hình trả về một số bệnh có khả năng liên quan kèm phần trăm xác suất dự đoán.

### 5. Gợi ý triệu chứng tiếp theo

Khi xác suất dự đoán chưa đủ cao hoặc thông tin triệu chứng chưa rõ, chatbot có thể hỏi thêm triệu chứng để thu hẹp khả năng dự đoán.

### 6. Cung cấp thông tin y khoa

Chatbot có thể trả lời các câu hỏi liên quan đến:

- Mô tả bệnh
- Nguyên nhân bệnh
- Phương pháp điều trị tham khảo

Dữ liệu phản hồi được lấy từ các file JSON trong thư mục `data/data_dict`.

## Công nghệ sử dụng

- Python
- Flask
- Pandas
- Scikit-learn
- SentenceTransformer / SBERT
- Random Forest
- HTML, CSS, JavaScript
- YAML configuration
- Pickle model files

## Cấu trúc thư mục

```text
Medical_Chatbot_v4/
├── configs/
│   └── paths_config.yaml
│
├── data/
│   ├── raw/
│   │   └── Final_Augmented_dataset_Diseases_and_Symptoms.csv
│   │
│   ├── processed/
│   │   ├── encoded_data.csv
│   │   ├── symptoms_labels.csv
│   │   ├── disease_labels.csv
│   │   └── label_encoder.pkl
│   │
│   └── data_dict/
│       ├── intent.json
│       ├── diseases_info.json
│       ├── response.json
│       ├── symptom_desc.json
│       └── old_symptom_desc.json
│
├── gui/
│   ├── static/
│   │   ├── style.css
│   │   └── scrollbar.css
│   │
│   └── templates/
│       └── index.html
│
├── models/
│   ├── symptoms_desc_embeddings.pkl
│   ├── intent_desc_embeddings.pkl
│   ├── old_symptoms_desc_embeddings.pkl
│   └── disease_embeddings.pkl
│
├── src/
│   ├── app.py
│   ├── main.py
│   ├── predict.py
│   ├── utils.py
│   ├── config_loader.py
│   ├── train_model.py
│   ├── train_random_forest.py
│   ├── data_processing.ipynb
│   └── EDA.ipynb
│
├── .gitignore
├── .gitattributes
└── README.md
```

## Luồng hoạt động hệ thống

1. Người dùng nhập câu hỏi hoặc triệu chứng trên giao diện web.
2. Frontend gửi nội dung đến Flask server thông qua route `/get`.
3. Flask gọi hàm xử lý chính trong `main.py`.
4. Hệ thống phân loại intent của câu nhập.
5. Nếu người dùng hỏi thông tin bệnh, hệ thống truy xuất dữ liệu trong file JSON.
6. Nếu người dùng yêu cầu dự đoán bệnh, hệ thống nhận diện triệu chứng, cập nhật session và chuyển triệu chứng thành vector.
7. Mô hình dự đoán bệnh dựa trên vector triệu chứng.
8. Chatbot trả về kết quả dự đoán hoặc câu hỏi gợi ý tiếp theo.

## API Backend

Backend được xây dựng bằng Flask trong file:

```text
src/app.py
```

Các route chính:

### Trang chủ

```text
GET /
```

Hiển thị giao diện chatbot.

### Gửi tin nhắn chatbot

```text
POST /get
```

Dữ liệu gửi lên có dạng JSON:

```json
{
  "message": "I have fever and cough",
  "session_id": "user_001"
}
```

Phản hồi trả về:

```json
{
  "reply": ["Based on your symptoms, you may have:", "Flu (85%)"]
}
```

### Xóa phiên chat

```text
POST /clear_session
```

Dữ liệu gửi lên:

```json
{
  "session_id": "user_001"
}
```

Route này dùng để xóa triệu chứng đã lưu trong phiên trò chuyện hiện tại.

## Cài đặt và chạy project

### 1. Clone project

```bash
git clone git@github.com:ngvuqnhi/Medical_Chatbot_v4.git
cd Medical_Chatbot_v4
```

### 2. Tạo môi trường ảo

```bash
python3 -m venv venv
source venv/bin/activate
```

Trên Windows:

```bash
venv\Scripts\activate
```

### 3. Cài đặt thư viện

Nếu project có file `requirements.txt`, chạy:

```bash
pip install -r requirements.txt
```

Nếu chưa có `requirements.txt`, có thể cài các thư viện cơ bản sau:

```bash
pip install flask pandas numpy scikit-learn sentence-transformers transformers torch pyyaml joblib
```

### 4. Chạy Flask app

Từ thư mục gốc của project, chạy:

```bash
python src/app.py
```

Sau đó mở trình duyệt tại:

```text
http://127.0.0.1:5000
```

## Cách sử dụng

Sau khi mở giao diện chatbot, người dùng có thể nhập các câu như:

```text
Hello
```

```text
I have a fever and cough
```

```text
I feel headache and fatigue
```

```text
Tell me about diabetes
```

```text
What causes asthma?
```

```text
How to treat flu?
```

Chatbot sẽ phản hồi tùy theo ý định của người dùng. Nếu câu nhập chứa triệu chứng, hệ thống sẽ dự đoán bệnh hoặc hỏi thêm triệu chứng để tăng độ chính xác.

## Dataset

Dữ liệu chính của project nằm tại:

```text
data/raw/Final_Augmented_dataset_Diseases_and_Symptoms.csv
```

Dữ liệu được xử lý và lưu lại trong thư mục:

```text
data/processed/
```

Một số file dữ liệu đã xử lý:

- `encoded_data.csv`
- `symptoms_labels.csv`
- `disease_labels.csv`
- `label_encoder.pkl`

Dataset được dùng để huấn luyện mô hình dự đoán bệnh dựa trên triệu chứng.

## Mô hình và dữ liệu nhúng

Các file embedding và mô hình liên quan được lưu trong thư mục:

```text
models/
```

Một số file chính:

- `symptoms_desc_embeddings.pkl`
- `intent_desc_embeddings.pkl`
- `old_symptoms_desc_embeddings.pkl`
- `disease_embeddings.pkl`

Các file này giúp hệ thống so khớp ngữ nghĩa giữa câu nhập của người dùng với triệu chứng, intent hoặc tên bệnh trong cơ sở dữ liệu.

## Huấn luyện và xử lý dữ liệu

Project có các file hỗ trợ xử lý dữ liệu và huấn luyện mô hình trong thư mục `src`:

```text
src/data_processing.ipynb
src/EDA.ipynb
src/train_model.py
src/train_random_forest.py
```

Các file này được dùng để:

- Khám phá dữ liệu
- Tiền xử lý dữ liệu
- Mã hóa triệu chứng và bệnh
- Huấn luyện mô hình học máy
- Lưu dữ liệu/mô hình phục vụ dự đoán

## Hạn chế

- Hệ thống chỉ mang tính chất hỗ trợ tham khảo, không thay thế bác sĩ.
- Chưa hỗ trợ chẩn đoán chính thức hoặc xử lý tình huống cấp cứu.
- Chưa tích hợp dữ liệu xét nghiệm, hình ảnh y khoa hoặc hồ sơ bệnh án.
- Chưa hỗ trợ giọng nói hoặc video call.
- Độ chính xác phụ thuộc vào chất lượng dataset và cách người dùng mô tả triệu chứng.
- Một số câu mô tả phức tạp có thể chưa được nhận diện đúng hoàn toàn.

## Hướng phát triển

Một số hướng phát triển trong tương lai:

- Mở rộng dataset với nhiều bệnh và triệu chứng hơn.
- Cải thiện mô hình NLP cho tiếng Việt và tiếng Anh.
- Tích hợp mô hình ngôn ngữ lớn để hội thoại tự nhiên hơn.
- Bổ sung khả năng nhận diện mức độ khẩn cấp của triệu chứng.
- Thêm chức năng lưu lịch sử trò chuyện cho từng người dùng.
- Tích hợp cơ sở dữ liệu thuốc, lịch hẹn hoặc hệ thống bệnh viện.
- Xây dựng phiên bản mobile-friendly hoàn chỉnh hơn.

## Tác giả

Nhóm 24 thực hiện đề tài **Medical Chatbot**  
Môn học: Trí tuệ nhân tạo  
Trường Đại học Sư phạm Kỹ thuật TP. Hồ Chí Minh
