# Applied NLP Lab — phạm vi và mục tiêu

## Mục tiêu của người học

Học kiến thức NLP qua bài toán có dữ liệu, huấn luyện, đánh giá và phân tích lỗi;
không chỉ đọc công thức hoặc gọi API. Các bài toán gồm xử lý text, gán nhãn tài
liệu, phân loại chủ đề, sentiment, content-based recommendation, embedding và
sau đó là gán nhãn token/Transformer. Đầu ra là mã chạy được và bằng chứng đánh
giá có thể trình bày trong portfolio.

## Hiện trạng đã kiểm tra

- `app/nlp_basics/tokenizer.py`: tokenizer và vocabulary minh họa.
- `app/nlp_basics/tfidf.py`: TF-IDF dạng dictionary; dùng tokenizer của RAG có bỏ dấu.
- `app/nlp_basics/attention.py`: attention minh họa bằng Python, chưa phải Transformer.
- `app/nlp_basics/mini_lm.py`: bigram ký tự; chưa phải neural language model.
- `app/embeddings/`: interface và adapter Sentence Transformer có sẵn.
- Chưa có pipeline train/evaluate cho classification, sentiment hoặc recommendation.

## Các quyết định đề xuất

1. Xây `app/nlp_lab/` độc lập; giữ `app/nlp_basics/` cho bài tự triển khai công thức.
2. Core lab chạy CPU với Python, NumPy, SciPy và scikit-learn. Phần PyTorch,
   Sentence Transformers và fine-tuning là dependency tùy chọn ở giai đoạn sau.
3. Bắt đầu bằng dữ liệu giả lập để kiểm tra cơ chế; bổ sung dữ liệu công khai có
   giấy phép/provenance trước khi tuyên bố kết quả thực tế. Không tự tải dữ liệu
   ngoài hoặc mô hình lớn trong bộ test mặc định.
4. Ba project cốt lõi: phân loại chủ đề học liệu, sentiment phản hồi khóa học,
   gợi ý bài học từ nội dung. Nhãn này không dùng để chẩn đoán hay quyết định điều trị.
5. Gán nhãn tài liệu và gán nhãn token là hai bài riêng: classification trước,
   NER/BIO có offset sau. Recommendation nội dung khác collaborative filtering.
6. Fit vocabulary, IDF, feature selection và model chỉ trên train; chọn cấu hình
   bằng validation; khóa test để báo cáo cuối. Chia nhóm theo nguồn/template hoặc
   tác giả trước khi làm augmentation; các biến thể gần trùng không được qua split.
7. Giữ dấu tiếng Việt, từ phủ định và tín hiệu cảm xúc theo cấu hình; không áp dụng
   bộ làm sạch chung cho mọi bài toán. NER dùng text gốc và offset gốc.
8. CLI là giao diện thực hành đầu tiên; chưa mở API/UI mới trước khi pipeline có
   kiểm thử, artifact và báo cáo. Không thay đổi hành vi RAG trong roadmap này.

## Ràng buộc chung

- Giữ nguyên `AGENTS.md` và các thay đổi đang có trong workspace.
- Dùng Python >=3.11; dependency NLP/torch tách khỏi dependency backend mặc định.
- Không dùng dữ liệu bệnh nhân thật, `.env` hoặc API key làm dữ liệu học.
- Provider embedding/fine-tuning đi qua adapter; test mặc định không tải model.
- Mọi ví dụ sinh câu trả lời y tế phải giữ disclaimer của repository và safety-first.
- Dataset giả lập phải ghi rõ synthetic/unreviewed; không gọi đó là benchmark thực tế.
- Các module, CLI, test trong roadmap là dự kiến trừ khi được đánh dấu đã có.

## Khi nào hoàn thành

Mỗi project phải có một lệnh train/evaluate tái lập, split manifest, baseline,
bảng metric, ít nhất một ablation, ví dụ lỗi và model/data card. Không yêu cầu
một mức F1 tùy tiện trên dữ liệu giả lập; yêu cầu đo đúng và giải thích được kết
quả, kể cả khi phương pháp mới không hơn baseline.

Lộ trình thực thi: [Applied NLP implementation plan](../superpowers/plans/2026-10-26-applied-nlp.md).
