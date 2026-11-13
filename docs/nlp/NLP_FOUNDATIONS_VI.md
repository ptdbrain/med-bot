# NLP foundations trong MedTutor

MedTutor hiện là một ứng dụng RAG. Phần này bổ sung các lab nhỏ để giải thích
những khối kỹ thuật tạo nên một hệ thống NLP/LLM, nhưng không biến dự án thành
một mô hình y khoa tự huấn luyện.

## Lộ trình thực hành tiếp theo

Xem [Applied NLP — lộ trình học và code](../superpowers/plans/2026-10-26-applied-nlp.md)
để xây pipeline xử lý text, phân loại chủ đề, sentiment và recommendation;
sau đó mở rộng embedding, NER và Transformer. Lộ trình ghi rõ kiến thức,
file/module cần viết, test, command và tiêu chí hoàn thành của từng chặng.
Các task trong lộ trình là kế hoạch, không phải tính năng đã được triển khai.

## Từ văn bản đến dự đoán token

```text
raw text
  -> normalization + tokenization
  -> vocabulary / token IDs
  -> embedding lookup: token ID -> vector
  -> positional information
  -> Transformer blocks
       self-attention -> residual + LayerNorm -> feed-forward -> residual + LayerNorm
  -> vocabulary logits
  -> softmax / next-token loss
  -> autoregressive decoding
```

`app/nlp_basics/tokenizer.py` có tokenizer tách từ/dấu câu và vocabulary có
`<pad>`, `<unk>`. Đây là baseline để học; tokenizer sản xuất thường dùng
BPE/Unigram subword để xử lý từ chưa gặp và nhiều ngôn ngữ.

`app/nlp_basics/mini_lm.py` là mô hình **bigram ký tự**. Nó đếm `P(x_t | x_{t-1})`
và sinh lần lượt từng ký tự. Mô hình này không phải Transformer và không có
năng lực ngôn ngữ đáng tin cậy; mục tiêu là làm rõ causal language modeling,
training counts và autoregressive generation trên CPU.

## TF-IDF, BM25 và embedding

`app/nlp_basics/tfidf.py` triển khai TF-IDF tối giản:

- `tf(t,d)` là tần suất thuật ngữ trong tài liệu, chuẩn hóa theo độ dài.
- `idf(t)` phạt các từ xuất hiện ở nhiều tài liệu.
- vector tài liệu được so sánh bằng cosine similarity.

BM25 trong `app/retrieval/bm25_store.py` mở rộng ý tưởng này bằng chuẩn hóa độ
dài tài liệu và giới hạn ảnh hưởng của term frequency. RAG hiện dùng BM25 cho
nhánh sparse; đây là lý do phải giữ lexical retrieval bên cạnh dense embedding.

`app/embeddings/sentence_transformer.py` là adapter embedding thực tế. Nó gọi
encoder Transformer đã huấn luyện sẵn để ánh xạ cả câu/chunk vào không gian
vector. Đây là **sử dụng embedding model**, không phải tự huấn luyện embedding.

## Attention và Transformer

`app/nlp_basics/attention.py` triển khai scaled dot-product attention:

```text
Q, K, V = linear projections(X)
scores = Q Kᵀ / √d_k
weights = softmax(scores + mask)
output = weights V
```

Causal mask đặt điểm tương lai thành `-∞`, để token tại vị trí `t` không nhìn
token `t+1`. Multi-head attention chỉ là nhiều phép attention với các phép
chiếu riêng rồi nối kết quả. Feed-forward, residual connection, LayerNorm và
positional encoding hoàn thiện Transformer decoder. Tham khảo bài báo
[Attention Is All You Need](https://arxiv.org/abs/1706.03762).

## Liên hệ với RAG hiện tại

- Chunker/tokenizer: biến tài liệu thành đơn vị có thể lập chỉ mục.
- TF-IDF/BM25: retrieval từ khóa, tốt cho thuật ngữ y khoa chính xác.
- Sentence Transformer: dense retrieval theo ngữ nghĩa.
- Reranker: đánh giá cặp query–chunk sau candidate retrieval.
- Ollama/Qwen: generator causal decoder bên ngoài ứng dụng.
- Citation, safety và abstention: lớp ứng dụng quanh generator.

## Những gì dự án chưa tuyên bố

Dự án chưa tự huấn luyện một LLM, chưa triển khai BPE production, chưa có
multi-head Transformer hoàn chỉnh bằng tay, chưa có pretraining corpus, SFT,
RLHF/DPO hay distributed training. Đây là giới hạn có chủ ý: các lab nền tảng
minh họa cơ chế; pipeline RAG dùng provider adapter cho mô hình thực tế.

## Chạy lab

```bash
/tmp/medtutor-audit-venv/bin/python -m pytest tests/test_nlp_basics.py tests/test_mini_lm.py -q
```

Các lab không cần torch, GPU, API key hay dữ liệu bệnh nhân. Nếu muốn học
training Transformer thực tế, bước tiếp theo là thêm một `TinyGPT` PyTorch
optional với corpus toy, causal cross-entropy, checkpoint và perplexity; không
nên dùng nó để trả lời y khoa.
