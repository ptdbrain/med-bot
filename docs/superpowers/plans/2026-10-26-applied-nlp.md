# Applied NLP Learning and Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans hoặc superpowers:subagent-driven-development khi thực thi từng task. Các checkbox dưới đây chưa phải mã đã triển khai.

**Goal:** Học và xây ba pipeline NLP ứng dụng có dữ liệu, baseline, đánh giá và phân tích lỗi, sau đó mở rộng sang embedding, token labeling và Transformer.

**Architecture:** `app/nlp_basics/` giữ các công thức tự triển khai; `app/nlp_lab/` chứa các pipeline thực hành dùng thư viện. CLI, dữ liệu, model artifact, test và tài liệu tách riêng; không đưa classifier sentiment vào đường trả lời y tế của RAG.

**Tech Stack:** Python >=3.11, pytest; NumPy/SciPy/scikit-learn cho core CPU; Sentence Transformers/PyTorch tùy chọn cho phần nâng cao.

**Spec:** [Applied NLP scope](../../nlp/APPLIED_NLP_SCOPE.md).

## Global Constraints

- Giữ nguyên `AGENTS.md` và các thay đổi đang có trong workspace.
- Dùng Python >=3.11; dependency NLP/torch tách khỏi dependency backend mặc định.
- Không dùng dữ liệu bệnh nhân thật, `.env` hoặc API key làm dữ liệu học.
- Provider embedding/fine-tuning đi qua adapter; test mặc định không tải model.
- Mọi ví dụ sinh câu trả lời y tế phải giữ disclaimer của repository và safety-first.
- Dataset giả lập phải ghi rõ synthetic/unreviewed; không gọi đó là benchmark thực tế.
- Các module, CLI, test trong roadmap là dự kiến trừ khi được đánh dấu đã có.

## Review Focus

1. Duplicate/template/source chung lọt qua train–test: Task 1 phải kiểm tra group overlap và normalized-text hash.
2. Vocabulary/IDF nhìn thấy validation/test: Task 3–4 phải có sentinel token chỉ xuất hiện ngoài train.
3. Tiếng Việt mất nghĩa vì bỏ dấu/phủ định; NER lệch offset: Task 2, 6 và 9 có fixture riêng.
4. Accuracy che giấu lớp thiểu số hoặc metric rỗng: Task 5 kiểm tra confusion matrix/F1 bằng số tính tay.
5. Recommendation tự đề xuất chính item, rò lịch sử tương lai, zero-vector: Task 7 có kiểm thử tự loại, cutoff thời gian và empty result.

## 1. Cách học và nhịp triển khai

Mỗi buổi 90 phút: 20 phút đọc khái niệm, 45 phút code, 15 phút xem lỗi/test,
10 phút ghi giải thích bằng lời của mình. Mỗi tuần dành một buổi chỉ để đọc
những dự đoán sai. Đây là thời lượng gợi ý, không phải cam kết tiến độ.

| Chặng | Nội dung | Thời gian gợi ý | Sản phẩm |
| --- | --- | --- | --- |
| 0 | Python, vector, xác suất, quy trình ML | 4–6 giờ | Tính tay cosine/loss, chạy mã nền tảng |
| 1 | Dataset, annotation, split và leakage | 8–12 giờ | Data card, split manifest |
| 2 | Tiền xử lý text tiếng Việt | 8–12 giờ | Cleaner cấu hình được, audit trước/sau |
| 3 | BoW, n-gram, TF-IDF, BM25 | 10–14 giờ | Lab feature và tìm kiếm tương đồng |
| 4 | Phân loại văn bản | 12–16 giờ | NB, Logistic Regression, Linear SVM |
| 5 | Evaluation và error analysis | 8–12 giờ | Confusion matrix, macro-F1, ablation |
| 6 | Sentiment thực hành | 10–14 giờ | Phản hồi khóa học, test phủ định |
| 7 | Recommendation theo nội dung | 10–14 giờ | Gợi ý học liệu + đánh giá ranking |
| 8 | Embedding và so sánh sparse/dense | 8–12 giờ | Adapter + bảng so sánh cùng split |
| 9 | Gán nhãn token/NER | 10–16 giờ, mở rộng | Span offsets, BIO, entity-level F1 |
| 10 | Model artifact và inference CLI | 6–10 giờ | Bundle, metadata, predict command |
| 11 | Neural NLP và Transformer encoder | 16–24 giờ, mở rộng | Embedding học được, encoder fine-tuning |
| 12 | Tiny causal LM | 16–24 giờ, tự chọn | Decoder nhỏ, loss/perplexity, checkpoint |

Chặng 0–8 + 10 thường cần khoảng 90–130 giờ. Với 8–10 giờ/tuần, dự trù khoảng
10–16 tuần rồi điều chỉnh theo kiểm tra đầu ra; phần nâng cao làm sau. Chỉ học
chặng kế tiếp khi giải thích được dữ liệu vào, đặc trưng, objective và metric
của chặng trước. Không cần học hết deep learning mới bắt đầu classification.

## 2. Tách rõ các loại bài toán

| Bài toán | Input | Output | Cách đo |
| --- | --- | --- | --- |
| Document classification | Một đoạn phản hồi/tài liệu | Một hoặc nhiều nhãn | Macro-F1, per-class recall |
| Sentiment | Một phản hồi | positive/negative/neutral | Macro-F1, nhầm positive ↔ negative |
| NER/token labeling | Văn bản gốc | Entity spans/BIO tags | Exact-span entity precision/recall/F1 |
| Content recommendation | Item hoặc lịch sử đã biết | Danh sách item xếp hạng | Recall@k, nDCG@k, coverage |
| Language modeling | Token prefix | Phân phối token tiếp theo | Cross-entropy, perplexity |

TF-IDF là cách biểu diễn text, không phải classifier hay LLM. Embedding là một
họ biểu diễn vector, không tự quyết định bài toán. Biết ghép đúng biểu diễn,
model, dữ liệu và metric là mục tiêu thực hành ở đây.

## 3. Cấu trúc code dự kiến

```text
app/nlp_basics/                 # ĐÃ CÓ: tokenizer, TF-IDF, attention, bigram
app/nlp_lab/
  data.py                      # schema, load/validate JSONL, group split
  preprocessing.py             # configurable Unicode/text cleaning
  features.py                  # BoW/TF-IDF builders, word/char n-grams
  classifiers.py               # model factory và text classification pipeline
  metrics.py                   # classification report, ranking metrics
  experiments.py               # train/validation orchestration, frozen test
  sentiment.py                 # sentiment config + slice analysis
  recommendation.py            # content-based item ranking
  encoders.py                  # sparse/dense interface, adapter existing embeddings
  tagging.py                   # spans/BIO conversion, exact entity metrics
  artifacts.py                 # bundle metadata và inference loading
scripts/nlp/
  __init__.py
  inspect_data.py
  train_classifier.py
  evaluate_classifier.py
  train_sentiment.py
  recommend.py
  compare_encoders.py
  predict.py
  run_tagging.py
  train_neural.py               # optional
  train_tiny_lm.py              # optional
  features_demo.py             # optional pure-Python starter
labs/nlp/                      # notebook mỏng: gọi module, xem kết quả, giải thích
  00_vectors.ipynb
  01_data_and_text.ipynb
  02_features.ipynb
  03_classification.ipynb
  04_sentiment.ipynb
  05_recommendation.ipynb
  06_embeddings.ipynb
  07_tagging.ipynb
  08_neural_nlp.ipynb
  09_tiny_lm.ipynb
  10_artifacts.ipynb
configs/nlp/                   # config JSON cho mỗi thí nghiệm
  classification.json
  sentiment.json
  recommendation.json
  encoders.json
  tagging.json
  neural.json
  tiny_lm.json
data/nlp/
  topic_classification.jsonl
  sentiment.jsonl
  catalog.jsonl
  interactions.jsonl
  recommendation_judgments.jsonl
  retrieval_queries.jsonl
  tagging.jsonl
  neural_text.jsonl
  tiny_lm_text.jsonl
  manifests/                   # cố định record ID theo split
  DATA_CARD.md
artifacts/nlp/                 # output local, thêm .gitignore lúc triển khai
reports/nlp/                   # metric JSON, dự đoán sai CSV, model cards
requirements-nlp.txt            # core CPU, chưa được tạo trong bước viết plan
requirements-nlp-neural.txt     # optional torch/model packages
```

Không dồn thuật toán vào notebook. Notebook chỉ hiển thị ví dụ, gọi module và
vẽ kết quả. CLI và pytest phải chạy được khi không mở notebook.

### Hợp đồng dữ liệu dùng xuyên suốt

```json
{"id":"r001","text":"Bài học dễ hiểu nhưng ví dụ còn ít.","label":"neutral","group_id":"course-a-template-01","source":"synthetic","synthetic":true}
```

Schema chung `TextRecord(id: str, text: str, label: str, group_id: str,
source: str, synthetic: bool)`. Split nằm trong manifest, không suy ra bằng vị
trí dòng. Labels hợp lệ nằm trong config task. Giữ thêm raw text; không ghi đè
văn bản gốc sau cleaning. Với dữ liệu thực, lưu license/provenance trong data card.

## Implementation status

Tasks 0–10 core modules are now implemented in `app/nlp_lab/` with 24 focused NLP tests. Tasks 11–12 (PyTorch neural encoder and TinyGPT) remain optional extensions and are intentionally not enabled by the default CPU lab.

## Task 0: Nền tảng tối thiểu và kiểm tra mã đã có

**Cần học:** list/dict/Counter, regex, Unicode, vector dot product, L2 norm,
cosine, log, xác suất có điều kiện; supervised learning, overfit và baseline.

**Code/đọc:** `app/nlp_basics/` và `tests/test_nlp_basics.py`, `tests/test_mini_lm.py`
đã có. Đọc từng hàm rồi tự tính một ví dụ 2–3 từ bằng giấy.

**Interfaces:** hiện có `TfidfVectorizer.fit/transform`, `cosine_similarity`,
`Vocabulary.build/encode/decode`, `scaled_dot_product_attention`, `BigramLanguageModel`.

- [ ] Chạy `python -m pytest tests/test_nlp_basics.py tests/test_mini_lm.py -q`; mong đợi PASS, ghi kết quả thực tế, không chép số test từ tài liệu cũ.
- [ ] Giải thích vì sao sparse TF-IDF và learned dense embedding khác nhau; vì sao bigram không phải Transformer.
- [ ] Làm đoạn mã starter ở cuối kế hoạch; thay query để quan sát zero vector/OOV.
- [ ] Tạo `labs/nlp/00_vectors.ipynb` chỉ dùng các hàm đã có, in norm, dot product và scores.

**Hoàn thành khi:** tự giải thích được vì sao hai câu không chung từ có cosine 0
với TF-IDF dù người đọc thấy chúng gần nghĩa; biết tránh chia cho norm bằng 0.

## Task 1: Dataset, gán nhãn tài liệu và split đúng

**Cần học:** unit of annotation; label guideline; imbalance; duplicate/near-duplicate;
annotation ambiguity; stratified, group và temporal split; data leakage.

**Files:** `app/nlp_lab/data.py`, `data/nlp/DATA_CARD.md`, JSONL + manifests,
`scripts/nlp/inspect_data.py`, `tests/nlp/test_data.py`.

**Interfaces:** `load_records(path: Path) -> list[TextRecord]`;
`validate_splits(records, manifest) -> None`; `create_group_split(records,
seed: int = 42, train_ratio: float = .7, validation_ratio: float = .15) -> dict[str, list[str]]`.
Test lấy phần còn lại; không hứa tỷ lệ chính xác khi group không chia nhỏ được.

- [ ] Viết RED tests: ID trùng/bỏ trống bị từ chối; cùng `group_id` hoặc normalized-text hash không được nằm hai split; ID trong manifest phải tồn tại đúng một lần.
- [ ] Chạy `python -m pytest tests/nlp/test_data.py -q`; mong đợi FAIL trước khi có implementation.
- [ ] Implement schema, loader, validation và split group xác định bằng seed; audit class distribution, độ dài và blank text. Chuẩn hóa hash bằng NFC + whitespace, không dùng nhãn khi dedup.
- [ ] Tạo fixture nhỏ 30–60 mẫu để test luồng. Sau đó soạn tập học liệu giả lập khoảng 300–600 mẫu chủ đề, 3 lớp `technical`, `learning_support`, `administration`; mỗi nhóm template giữ trong một split.
- [ ] Gán nhãn 30 mẫu trước, ghi lý do/độ mơ hồ, sửa guideline rồi mới mở rộng; không xem nhãn AI tạo là đã được chuyên gia duyệt.
- [ ] Chạy lại tests; mong đợi PASS. CLI `python -m scripts.nlp.inspect_data --dataset data/nlp/topic_classification.jsonl --manifest data/nlp/manifests/topic.json` in số mẫu/lớp/group/overlap.

**Hoàn thành khi:** giải thích được một ví dụ leakage và chỉ ra test chặn nó;
data card phân biệt rõ synthetic fixture với dữ liệu công khai đã kiểm tra license.

## Task 2: Xử lý text theo bài toán

**Cần học:** NFC/NFKC, regex, whitespace, HTML, URLs/emails/numbers, lowercase,
stopwords, stemming vs lemmatization, tiếng Việt có dấu, syllable vs word token.
Tách tiếng Việt bằng khoảng trắng chưa phải word segmentation hoàn chỉnh.

**Files:** `app/nlp_lab/preprocessing.py`, `tests/nlp/test_preprocessing.py`.

**Interfaces:** `TextCleaner(config: PreprocessConfig).transform(texts: list[str]) -> list[str]`;
`PreprocessConfig(unicode_form="NFC", lowercase=True, strip_accents=False,
replace_urls=True, remove_stopwords=False, preserve_negation=True)`.
Cleaner là scikit-learn transformer có `fit`, `transform`, `get_params` qua
`BaseEstimator/TransformerMixin`, không học vocabulary ở bước cleaning.

- [ ] RED tests với `"không tốt"`, `"chưa hài lòng"`, emoji, URL, NFC/NFD và text rỗng; `clean(clean(x)) == clean(x)`; giữ raw text không bị sửa tại chỗ.
- [ ] Chạy `python -m pytest tests/nlp/test_preprocessing.py -q`; mong đợi FAIL.
- [ ] Implement cleaner bảo toàn dấu/phủ định mặc định; HTML parser dùng adapter có sẵn hoặc bước riêng, không dùng regex đơn giản để diễn giải mọi HTML.
- [ ] Thêm bảng trước/sau cho 20 mẫu lỗi và các cấu hình task-specific; NER không dùng bản text bị thay đổi offset.
- [ ] Chạy lại tests; mong đợi PASS.

**Hoàn thành khi:** giải thích được vì sao bỏ dấu, bỏ `không` hoặc emoji có thể làm
sentiment kém đi; biết rằng cleaning mạnh hơn không đồng nghĩa tốt hơn.

## Task 3: BoW, n-gram, TF-IDF và so sánh BM25

**Cần học:** count/binary features, TF/DF/IDF, smoothing, sparse CSR, L2 normalization,
word unigram/bigram, char n-gram, min_df/max_df; memory theo số phần tử khác 0.

**Files:** đọc `app/nlp_basics/tfidf.py`; tạo `app/nlp_lab/features.py`,
`tests/nlp/test_features.py`, `labs/nlp/02_features.ipynb` và `requirements-nlp.txt`.

**Interfaces:** `build_vectorizer(kind: str, analyzer: str = "word",
ngram_range: tuple[int, int] = (1, 2)) -> CountVectorizer | TfidfVectorizer`.
Core dùng sklearn vectorizer giữ dấu; không tái sử dụng tokenizer bỏ dấu của RAG
cho mọi task. `kind` chỉ nhận `count`, `tfidf` và `binary`.

- [ ] RED tests: từ chỉ có ở test không vào vocabulary; cosine của zero vector có kết quả hữu hạn; output sparse; `"không tốt"` có feature bigram khi bật `(1,2)`.
- [ ] Chạy `python -m pytest tests/nlp/test_features.py -q`; mong đợi FAIL.
- [ ] Implement builder; thêm NumPy/SciPy/scikit-learn vào `requirements-nlp.txt` độc lập với backend. Ghi versions thực đã chạy trong report.
- [ ] Fit trên train rồi transform validation/test; in 10 feature weights, shape, `nnz` và tỷ lệ OOV. Không `.toarray()` trên toàn corpus.
- [ ] Đối chiếu công thức TF-IDF tự viết và sklearn: chỉ so sánh sau khi đồng nhất tokenizer, TF, smoothing và normalization.
- [ ] Dùng `app/retrieval/bm25_store.py` để minh họa saturation/length normalization; không gọi BM25 là classifier.
- [ ] Chạy lại tests; mong đợi PASS.

**Hoàn thành khi:** trình bày được ảnh hưởng của n-gram và lý do fit IDF toàn bộ
dataset là leakage dù không nhìn label test.

## Task 4: Project A — phân loại chủ đề văn bản

**Cần học:** Bayes, log probability, smoothing; logistic loss, linear decision
boundary, regularization; SVM margin; class_weight; single-label vs multi-label.

**Files:** `app/nlp_lab/classifiers.py`, `app/nlp_lab/experiments.py`,
`scripts/nlp/train_classifier.py`, `configs/nlp/classification.json`,
`tests/nlp/test_classification.py`. Consumes data/cleaner/vectorizer từ Task 1–3.

**Interfaces:** `build_classifier(name: str, seed: int = 42)` hỗ trợ `dummy`,
`multinomial_nb`, `logistic_regression`, `linear_svm`;
`build_text_pipeline(config: dict) -> sklearn.pipeline.Pipeline`.

- [ ] RED tests: pipeline fit/predict trả đúng số nhãn; vocabulary không chứa sentinel từ validation; từ rỗng/OOV không crash; refit thay state cũ thay vì cộng dồn.
- [ ] Chạy `python -m pytest tests/nlp/test_classification.py -q`; mong đợi FAIL.
- [ ] Implement pipeline cleaner → vectorizer → classifier. Dummy dùng `most_frequent`; NB nhận count/TF-IDF không âm; Logistic Regression và LinearSVC dùng `class_weight="balanced"` làm một cấu hình so sánh, không áp vào NB như cùng API.
- [ ] Train NB trước để hiểu baseline; thêm LR và SVM sau. LinearSVC không có `predict_proba`; dùng decision score và đặt tên đúng, không gọi đó là probability.
- [ ] Implement `train_classifier --config ...`: đọc split cố định, fit train, chọn validation macro-F1, chưa mở test. Ghi config/seed/hash/split/model summary trong run directory.
- [ ] Chạy lại tests; mong đợi PASS. Tự đọc 10 dự đoán và 10 feature trọng số lớn của mỗi lớp nếu model hỗ trợ.

**Hoàn thành khi:** có baseline dummy và ít nhất một model học được, biết giải
thích điều kiện dùng NB/LR/SVM; không đặt mục tiêu F1 0.9 tùy tiện trên fixture.

## Task 5: Evaluation, chọn mô hình và phân tích lỗi

**Cần học:** confusion matrix, accuracy, per-class precision/recall, macro/micro/
weighted F1; support; class imbalance; threshold; validation tuning; test lock.

**Files:** `app/nlp_lab/metrics.py`, hoàn thiện `app/nlp_lab/experiments.py`,
`scripts/nlp/evaluate_classifier.py`, `tests/nlp/test_metrics.py`.

**Interfaces:** `classification_metrics(y_true, y_pred, labels: list[str]) -> dict`;
`evaluate_classifier(model, records, labels) -> dict`;
`write_run_report(report: dict, predictions: list[dict], out_dir: Path) -> None`.
Task 7 bổ sung `ranking_metrics(retrieved_ids: list[str], relevant_ids: set[str],
k: int) -> dict` cùng kiểm thử ranking riêng; không dùng classification F1
để thay thế metric xếp hạng.

- [ ] RED test tính tay: true=`["a","a","b","b"]`, pred=`["a","b","b","b"]`; accuracy=.75, confusion=`[[1,1],[0,2]]`, macro-F1≈.733333. Lớp không được dự đoán có precision=0 kèm support; test empty-set báo không có dữ liệu, không cho perfect score.
- [ ] Chạy `python -m pytest tests/nlp/test_metrics.py -q`; mong đợi FAIL.
- [ ] Implement metric với label order cố định và quy tắc `zero_division=0`; export lỗi với `id, raw_text, clean_text, true_label, predicted_label, score_type, score`.
- [ ] So sánh dummy/NB/LR/SVM trên cùng validation. Ablation: unigram vs bigram, word vs char, bỏ/giữ dấu, bỏ/giữ stopwords — đổi một yếu tố mỗi lần.
- [ ] Khóa cấu hình đã chọn, chạy test một lần để báo cáo; nếu nhìn test rồi sửa model, ghi rõ test đã thành development data và cần test mới.
- [ ] Chạy lại tests; mong đợi PASS. Viết ít nhất 15 phân tích lỗi hoặc toàn bộ lỗi nếu ít hơn; không lặp lại text rồi gọi đó là giải thích.

**Hoàn thành khi:** chỉ ra được lớp yếu, lỗi dữ liệu vs lỗi biểu diễn, và một
thay đổi có kiểm chứng; báo cả regression và độ lệch kết quả giữa các split.

## Task 6: Project B — sentiment phản hồi khóa học

**Cần học:** polarity vs topic; neutral/mixed; negation, intensifier, sarcasm,
emoji, tiếng lóng/không dấu; class ambiguity; sentiment không phải nhận diện bệnh.

**Files:** `app/nlp_lab/sentiment.py`, `scripts/nlp/train_sentiment.py`,
`data/nlp/sentiment.jsonl`, `configs/nlp/sentiment.json`,
`tests/nlp/test_sentiment.py`, `labs/nlp/04_sentiment.ipynb`.

**Interfaces:** `sentiment_config() -> dict` tạo pipeline Task 4;
`evaluate_sentiment_slices(predictions: list[dict]) -> dict` dùng các tag trong
dataset: `negation`, `no_accents`, `emoji`, `mixed`, `slang`.

- [ ] RED tests giữ `không/chưa/chẳng`; các mẫu ngoài miền vẫn trả score type đúng; đối chiếu guideline: `"Không tốt"` negative, `"Không tệ"` positive, `"Tạm được"` neutral trong fixture đã khai báo.
- [ ] Chạy `python -m pytest tests/nlp/test_sentiment.py -q`; mong đợi FAIL.
- [ ] Soạn khoảng 300–600 phản hồi giả lập đa dạng, group theo template/course; label `positive/negative/neutral`, tag slice. Tách riêng challenge set phủ định khỏi dữ liệu để fit.
- [ ] Train unigram baseline, rồi thêm word bigram và char n-gram; không hard-code ba câu test thành luật phân loại.
- [ ] So sánh macro-F1 và confusion positive ↔ negative; ghi tỷ lệ nhãn mơ hồ và thất bại với mỉa mai. Không tuyên bố model hiểu phủ định chỉ vì đúng vài câu fixture.
- [ ] Chạy lại tests; mong đợi PASS; chạy `python -m scripts.nlp.train_sentiment --config configs/nlp/sentiment.json` để xuất report.

**Hoàn thành khi:** có báo cáo theo từng slice và giải thích được liệu feature
mới giúp phủ định hay chỉ ghi nhớ từ xuất hiện trong train.

## Task 7: Project C — gợi ý học liệu theo nội dung

**Cần học:** content-based vs collaborative filtering, cosine, candidate filtering,
item/user profiles, cold start, popularity baseline, diversity và offline ranking.

**Files:** `app/nlp_lab/recommendation.py`, `scripts/nlp/recommend.py`,
`data/nlp/catalog.jsonl`, `data/nlp/interactions.jsonl`,
`data/nlp/recommendation_judgments.jsonl`, `configs/nlp/recommendation.json`,
`tests/nlp/test_recommendation.py`, `labs/nlp/05_recommendation.ipynb`.

**Interfaces:** `ContentRecommender.fit(items: list[dict]) -> ContentRecommender`;
`recommend_item(item_id: str, k: int = 5) -> list[Recommendation]`;
`recommend_history(seen_ids: list[str], k: int = 5) -> list[Recommendation]`;
`Recommendation(item_id: str, score: float, shared_terms: list[str])`.

- [ ] RED tests: loại item query và toàn bộ seen items; không trùng output; zero-vector trả `[]`; unknown ID báo lỗi; k<=0 bị từ chối; tie-break theo item ID để tái lập.
- [ ] Chạy `python -m pytest tests/nlp/test_recommendation.py -q`; mong đợi FAIL.
- [ ] Tạo catalog khoảng 100–200 bài học tổng quát với `id,title,description,tags`; TF-IDF trên title+description+tags; mean vector các item đã xem tạo profile đơn giản.
- [ ] Chỉ fit catalog tồn tại tại thời điểm đánh giá. Lịch sử user phải trước cutoff; item tương lai/lượt xem test không được vào profile. Nếu chỉ có quan hệ item-item có nhãn, gọi đúng đó là offline item-similarity evaluation.
- [ ] Implement ranking và explanation bằng shared TF-IDF terms; không nói cosine là xác suất người dùng thích. Nguồn ứng viên cần được ghi lại.
- [ ] Ranking metric tests tính tay cho relevance `[0,1,1]`: Recall@2=.5, MRR=.5, nDCG@2≈.386853 khi chỉ có hai relevant items trong ground truth; dùng label độc lập với chính similarity score.
- [ ] Chạy lại tests; mong đợi PASS. CLI `python -m scripts.nlp.recommend --config configs/nlp/recommendation.json --item lesson-001 --top-k 5` in score và lý do.

**Hoàn thành khi:** có đánh giá ranking và ví dụ cold-start; phân biệt được
recommendation nội dung này với việc đã xây recommender collaborative hoàn chỉnh.

## Task 8: So sánh TF-IDF và dense embedding

**Cần học:** one-hot vs static embedding vs contextual embedding; bi-encoder,
mean pooling, cosine/dot product, L2 normalization, semantic search, domain shift.

**Files:** `app/nlp_lab/encoders.py`, `scripts/nlp/compare_encoders.py`,
`data/nlp/retrieval_queries.jsonl`, `configs/nlp/encoders.json`,
`tests/nlp/test_encoders.py`, `labs/nlp/06_embeddings.ipynb`.

**Interfaces:** `TextEncoder.encode_documents(texts: list[str]) -> FeatureMatrix`;
`encode_queries(texts: list[str]) -> FeatureMatrix`; `FeatureMatrix` là CSR hoặc
NumPy array 2D. `SparseTextEncoder` fit IDF trên train/corpus được phép;
`DenseTextEncoder` bọc `app/embeddings/base.py` provider đã có, không gọi model
trực tiếp từ CLI hay route. Quy tắc so sánh sparse/dense nằm trong adapter.

- [ ] RED tests dùng fake embedding provider: shape/batch/count đúng; cosine khi vector zero; provider lỗi không âm thầm thay bằng embedding ngẫu nhiên.
- [ ] Chạy `python -m pytest tests/nlp/test_encoders.py -q`; mong đợi FAIL.
- [ ] Implement adapter sparse/dense, cache có fingerprint model+preprocess+text; feature dimensions khác nhau là hợp lệ khi so sánh các model độc lập.
- [ ] CLI yêu cầu chọn sparse-only hoặc đường dẫn model local đã có; model download chỉ khi người chạy chủ động bật. Không bắt tải model để hoàn thành core lab.
- [ ] So sánh trên cùng queries/qrels, candidate pool và split: Recall@k/nDCG, inference latency, kích thước index; thêm các cặp paraphrase không chung từ và thuật ngữ chính xác.
- [ ] Thử frozen dense embedding + Logistic Regression cho classification; đó là feature extraction, không phải fine-tuning encoder.
- [ ] Chạy lại tests; mong đợi PASS. Nếu chưa chạy dense thật, report ghi `not_run`, không dùng fake score như kết quả model.

**Hoàn thành khi:** biết khi nào TF-IDF thắng, khi nào embedding hữu ích, và việc
sử dụng encoder có sẵn khác việc tự huấn luyện nó ở điểm nào.

## Task 9: Gán nhãn token và NER — mở rộng sau baseline

**Cần học:** token classification vs document classification, spans, BIO,
subword alignment, entity-level metric; mơ hồ/nested entities ngoài scope đầu tiên.

**Files:** `app/nlp_lab/tagging.py`, `scripts/nlp/run_tagging.py`,
`data/nlp/tagging.jsonl`, `configs/nlp/tagging.json`,
`tests/nlp/test_tagging.py`, `labs/nlp/07_tagging.ipynb`.

**Interfaces:** `Entity(start: int, end: int, label: str)` dùng Python Unicode
code-point offset, end exclusive;
`validate_entities(text: str, entities: list[Entity]) -> None`;
`spans_to_bio(text: str, tokens: list[TokenSpan], entities) -> list[str]`;
`entity_metrics(gold, predicted) -> dict`.
`TokenSpan(text: str, start: int, end: int)` ánh xạ về raw text.

- [ ] RED tests: offset chứa ký tự tiếng Việt/emoji cắt đúng raw substring; nested/overlap bị từ chối trong scope flat NER; `I-X` không có `B-X` trước bị báo lỗi; metric exact span tính tay.
- [ ] Chạy `python -m pytest tests/nlp/test_tagging.py -q`; mong đợi FAIL.
- [ ] Tạo nhãn `COURSE`, `ORG`, `DATE` trên khoảng 100–200 ví dụ thông báo học tập; không dùng tên bệnh nhân hay gán nhãn chẩn đoán.
- [ ] Implement span/BIO và baseline regex/dictionary trước; ghi rõ baseline luật chưa phải mô hình NER học được.
- [ ] Khi làm encoder token classifier, special/padding tokens nhận ignore index; chỉ chọn một policy nhất quán cho subword continuation và lưu policy trong model card.
- [ ] Chạy lại tests; mong đợi PASS. CLI `python -m scripts.nlp.run_tagging --config configs/nlp/tagging.json` xuất span, substring và entity-level report.

**Hoàn thành khi:** phân biệt được token accuracy với exact entity F1; chỉ ra
được tại sao normalize text trước khi tính offset có thể làm annotation sai.

## Task 10: Đóng gói model và inference tái lập

**Cần học:** train-serving consistency, artifact metadata, config/version/hash,
batch inference, out-of-vocabulary, score calibration vs decision scores.

**Files:** `app/nlp_lab/artifacts.py`, `scripts/nlp/predict.py`,
`tests/nlp/test_artifacts.py`, `labs/nlp/10_artifacts.ipynb`.

**Interfaces:** `save_bundle(pipeline, metadata: dict, path: Path) -> None`;
`load_bundle(path: Path) -> ModelBundle`; `ModelBundle.predict(texts: list[str]) -> list[dict]`.
Bundle chứa toàn bộ cleaner+vectorizer+model, label order, package versions,
preprocess config, dataset hash, split IDs, metric và score type.

- [ ] RED test round-trip giữ prediction/label order; bundle thiếu version/config bị báo lỗi; batch rỗng trả `[]`; OOV không thành confident probability do tên field gây hiểu nhầm.
- [ ] Chạy `python -m pytest tests/nlp/test_artifacts.py -q`; mong đợi FAIL.
- [ ] Implement save/load cho artifact local do lab tạo; lưu raw text và transformed text trong debug report thay vì log dữ liệu người dùng mặc định.
- [ ] CLI `python -m scripts.nlp.predict --artifact artifacts/nlp/topic/model.joblib --text "Tôi cần hỗ trợ đăng ký lớp"` trả label + score_type + score.
- [ ] Chạy lại tests; mong đợi PASS; viết model card so sánh baseline, scope, hạn chế và cách chạy lại từ dữ liệu gốc.
- [ ] Chỉ cân nhắc UI/API demo sau khi các contract này ổn định; mọi route mới gọi service/adapter và có test riêng.

**Hoàn thành khi:** chạy lại được inference sau khi tắt process training; giải
thích được mọi file cần thiết chứ không chỉ còn một model pickle rời.

## Task 11: Neural NLP và encoder Transformer — tùy chọn

**Cần học:** tensor shape, autograd, batch, train/eval mode, padding mask,
embedding lookup, loss, optimizer, learning rate, dropout, early stopping;
self-attention, multi-head, residual, LayerNorm và positional information.

**Files:** `app/nlp_lab/neural/{data,models,training}.py`,
`requirements-nlp-neural.txt`, `scripts/nlp/train_neural.py`,
`configs/nlp/neural.json`, `tests/nlp/test_neural.py`,
`labs/nlp/08_neural_nlp.ipynb`. Dependency này không import khi chạy core lab.

**Interfaces:** `MeanEmbeddingClassifier(vocab_size, embedding_dim, num_classes,
pad_id)`; `forward(input_ids, attention_mask) -> logits [B,C]`;
`TinyEncoderClassifier(vocab_size, embedding_dim, num_classes, pad_id,
n_heads: int = 4, n_layers: int = 2)` có cùng forward contract để so sánh với
mean pooling; dùng positional embedding và `nn.TransformerEncoder`.
`train_epoch(model, loader, optimizer, device) -> float`;
`evaluate_epoch(model, loader, device) -> dict`.

- [ ] RED tests shape, gradient hữu hạn, padding không ảnh hưởng pooled embedding,
  eval mode tắt dropout, loss trên tiny batch có thể giảm; không dùng seed để đòi
  một chuỗi số floating-point giống nhau trên mọi thiết bị.
- [ ] Chạy `python -m pytest tests/nlp/test_neural.py -q`; mong đợi FAIL trong môi trường đã cài optional dependencies.
- [ ] Implement `nn.Embedding` + masked mean + linear head, train trên cùng split
  sentiment/classification; phân biệt learned lookup embedding với sentence embedding pretrained.
- [ ] Nếu tự làm skip-gram/negative sampling để hiểu embedding tĩnh, để thành lab
  phụ có test objective riêng; không thêm trước khi classifier đơn giản hoạt động.
- [ ] Khi mean-embedding baseline ổn định, thêm `TinyEncoderClassifier` với padding
  mask và positional embedding; kiểm tra shape `[B,C]`, gradient và ảnh hưởng
  padding. Báo rõ model encoder nhỏ được train từ đầu có thể thua TF-IDF.
- [ ] Bước sau mới fine-tune encoder pretrained qua adapter, so sánh cùng frozen
  encoder và TF-IDF baseline. Lưu model/tokenizer revision, tokenizer max length,
  truncation policy, learning rate, best-validation checkpoint và early stopping.
- [ ] Chạy lại tests; mong đợi PASS; CLI `python -m scripts.nlp.train_neural --config configs/nlp/neural.json` ghi thời gian/RAM và kết quả thật hoặc `not_run`.

**Hoàn thành khi:** biết gradient cập nhật những tham số nào ở frozen encoder,
linear probe và full fine-tuning; không gọi một MLP dùng embedding là Transformer.

## Task 12: Tiny causal LM — tự chọn sau NLP ứng dụng

**Cần học:** next-token objective, shifted targets, causal attention, cross-entropy,
perplexity, temperature/top-k sampling, checkpoint, train/validation contamination.

**Files:** `app/nlp_lab/tiny_lm/{tokenizer,model,training}.py`,
`scripts/nlp/train_tiny_lm.py`, `configs/nlp/tiny_lm.json`,
`data/nlp/tiny_lm_text.jsonl`, `tests/nlp/test_tiny_lm.py`,
`labs/nlp/09_tiny_lm.ipynb`.

**Interfaces:** `TinyDecoder(vocab_size, block_size, d_model, n_heads, n_layers)`;
`forward(ids) -> logits [B,T,V]`; `language_model_loss(logits, targets) -> Tensor`;
`generate(model, prefix, max_new_tokens, seed) -> list[int]`.

- [ ] RED tests: thay token tương lai không đổi logits tại prefix trong eval mode;
  shape/shift targets đúng; loss có gradient; `nll=ln(4)` cho perplexity=4;
  padding không được tính vào loss; sample không vượt vocabulary/context limit.
- [ ] Chạy `python -m pytest tests/nlp/test_tiny_lm.py -q`; mong đợi FAIL.
- [ ] Implement decoder nhỏ khoảng 1–2 lớp, d_model=64, heads=4; corpus toy tổng quát.
  Split theo tài liệu trước khi tạo sliding windows để không tràn cửa sổ qua split.
- [ ] Train CPU ngắn để kiểm chứng optimizer/checkpoint, ghi train/validation NLL,
  perplexity và sample thật; không dùng sample dễ đọc làm bằng chứng hiểu ngôn ngữ.
- [ ] Chạy lại tests; mong đợi PASS. CLI `python -m scripts.nlp.train_tiny_lm --config configs/nlp/tiny_lm.json` ghi parameter count và cấu hình thực.

**Hoàn thành khi:** tự giải thích được forward → loss → backward → step và causal
mask; gọi sản phẩm là toy language model, không gọi là LLM y khoa đáng tin cậy.

## 4. Mã khởi động chạy được ngay với repository hiện có

Đoạn dưới dùng TF-IDF đã có; chưa cần sklearn, torch, model download hoặc API key.
Nó minh họa retrieval/feature, chưa huấn luyện classifier hay sentiment model.
Tokenizer hiện có bỏ dấu; hãy quan sát giới hạn này trước khi làm Task 2–3.

```bash
python - <<'PY'
from app.nlp_basics.tfidf import TfidfVectorizer, cosine_similarity

train_documents = [
    "lap trinh python xu ly du lieu",
    "dang ky khoa hoc va hoc phi",
    "ho tro nguoi hoc truy cap tai lieu",
]
vectorizer = TfidfVectorizer().fit(train_documents)
train_vectors = vectorizer.transform(train_documents)
query_vector = vectorizer.transform(["python xu ly du lieu"])[0]
ranked = sorted(
    enumerate(train_vectors),
    key=lambda item: cosine_similarity(query_vector, item[1]),
    reverse=True,
)
for index, vector in ranked:
    score = cosine_similarity(query_vector, vector)
    if score > 0:
        print(round(score, 3), train_documents[index])
assert vectorizer.transform(["zzzz_oov_only"])[0] == {}
PY
```

**Bài tập tiếp:** thêm một tài liệu rất dài, đổi query có dấu/không dấu, thử câu
đồng nghĩa không chung từ. Giải thích mọi thay đổi score, không chỉ chạy script.

### Skeleton pipeline cho Task 4 — cần dependency và dữ liệu của các task trước

Đây là code mẫu, không phải metric đã đo. Khi triển khai thực tế thay toy rows
bằng train/validation records và chèn cleaner đã test ở Task 2.

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

train_texts = [
    "học lập trình python", "bài tập python xử lý text",
    "hướng dẫn đăng ký lớp", "đóng học phí và đăng ký",
    "hỗ trợ học viên truy cập", "học viên cần hỗ trợ tài khoản",
]
train_labels = ["technical", "technical", "administration", "administration",
                "learning_support", "learning_support"]
validation_texts = ["bài tập python", "đăng ký học phí", "hỗ trợ tài khoản"]
validation_labels = ["technical", "administration", "learning_support"]

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
])
pipeline.fit(train_texts, train_labels)  # vocabulary/IDF chỉ fit train
predicted = pipeline.predict(validation_texts)
print(classification_report(validation_labels, predicted, zero_division=0))
```

Toy rows có lặp từ theo nhãn để dễ theo dõi nên điểm cao không có giá trị
benchmark. Project chính phải dùng group split và các challenge slices đã nêu.

## 5. Quy trình code cho mỗi task

1. Viết một test hành vi cụ thể; chạy và thấy thất bại vì chức năng chưa có.
2. Implement nhỏ nhất đủ qua test; thêm đầu vào lỗi/biên có ý nghĩa.
3. Chạy test task, rồi `python -m pytest tests -q` khi tích hợp code vào repo.
4. Ghi command, config, versions, seed, dataset/split hashes và kết quả thật.
5. Viết vài dòng: model sai gì, giả thuyết vì sao, phép thử nào kiểm chứng được.
6. Review diff và chỉ commit các file của task khi thực sự muốn tạo checkpoint;
   không stage toàn bộ workspace đang có thay đổi khác.

Với thay đổi chỉ là tài liệu như bản kế hoạch này, kiểm tra link/nội dung và chạy
code mẫu phù hợp; không cần tạo test để khẳng định tài liệu chứa đúng một câu chữ.

## 6. Bộ sản phẩm để đưa vào portfolio

- Project A: topic classifier + dummy/NB/LR/SVM comparison + confusion matrix.
- Project B: sentiment + negation/no-accent slices + 15 ví dụ phân tích lỗi.
- Project C: content recommender + qrels độc lập + Recall/nDCG + explanation.
- Tùy chọn: NER span labeling, embedding comparison thật và neural encoder.
- Tiny LM là minh họa bổ sung về training, không thay thế ba project ứng dụng.

Mỗi project có README, data card, model card, một lệnh tái lập, tests, bảng ablation,
chi phí chạy và giới hạn. Khi phỏng vấn có thể nói: “Tôi bắt đầu với baseline,
kiểm soát leakage, chọn metric theo bài toán rồi mới thử embedding/Transformer.”
Chỉ nói đã làm phần nào khi artifact và report phần đó thực sự tồn tại.

## 7. Tài liệu học gắn với từng task

- Task 0–3: [Stanford — TF-IDF](https://nlp.stanford.edu/IR-book/html/htmledition/tf-idf-weighting-1.html).
- Task 3–4: [scikit-learn — Feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html).
- Task 1, 4–5: [scikit-learn — Common pitfalls và data leakage](https://scikit-learn.org/stable/common_pitfalls.html).
- Task 9: [Hugging Face — Token classification](https://huggingface.co/learn/llm-course/en/chapter7/2).
- Task 11–12: [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Task 12: [Hugging Face — Training a causal language model](https://huggingface.co/learn/llm-course/en/chapter7/6).

Dùng tài liệu gốc để hiểu thuật toán, sau đó quay về fixture/code trong repo.
Không coi việc đọc xong một khóa học là đã hoàn thành project.
