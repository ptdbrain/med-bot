# MedTutor RAG - Tai lieu trinh bay ky thuat khi phong van

## 1. Du an giai quyet bai toan gi?

MedTutor la tro ly hoc tap y khoa co kha nang doc PDF, DOCX, HTML, Markdown,
van ban, transcript audio/video va noi dung OCR tu anh. He thong tra loi cau hoi
dua tren tai lieu da nap, kem nguon va vi tri trang/section khi co.

Day la he thong ho tro hoc tap, khong phai he thong chan doan hay ke don. Cau
hoi co dau hieu cap cuu duoc xu ly boi safety guardrail truoc retrieval. Neu
khong tim thay ngu canh du lien quan, he thong phai bao tai lieu khong du thong
tin thay vi dua mot chunk gan nhat nhung sai chu de cho LLM.

## 2. Kien truc tong the

```text
PDF/DOCX/HTML/Text/Image/Audio/Video
        |
        v
Loader/OCR/STT adapter
        |
        v
Document + metadata
        |
        v
Sentence-aware chunking
        |
        +--> SQLite metadata/parent sections
        +--> BGE-M3 embedding --> SQLite Dense hoac Qdrant
        +--> BM25 sparse index

Question
  |
  +--> PII redaction
  +--> Emergency/medical safety guardrail
  +--> Dense retrieval + BM25
  +--> Weighted Reciprocal Rank Fusion
  +--> Lexical hoac cross-encoder reranking
  +--> Diversity selection
  +--> Relevance gate
  +--> Qwen3 generation qua Ollama
  +--> Citations + medical disclaimer
```

Backend dung FastAPI. Metadata va parent section duoc luu trong SQLite. Dense
vector co hai adapter: `sqlite-dense` de chay local khong can Docker va Qdrant
cho moi truong co tinh dong thoi/production. Moi provider deu di qua interface
hoac factory, khong duoc goi truc tiep trong API route.

## 3. Du an dung nhung mo hinh nao?

### Embedding: BAAI/bge-m3

BGE-M3 duoc dung de ma hoa cau hoi va chunk thanh vector dense 1024 chieu.
Model ho tro nhieu ngon ngu, phu hop khi cau hoi bang tieng Viet nhung giao
trinh goc bang tieng Anh.

Ve kien truc, BGE-M3 thuoc ho encoder Transformer. Dau vao duoc tokenizer chia
thanh token, qua cac khoi self-attention va feed-forward de tao contextual
representations. Sentence Transformers lay bieu dien cho toan sequence, sau do
chuan hoa L2. Do cosine similarity giua query vector va document vector vi vay
co the tinh bang tich vo huong tren cac vector da chuan hoa.

Trong du an nay, BGE-M3 dang duoc su dung cho dense single-vector retrieval.
Khong nen tuyen bo da dung day du ba kha nang dense, sparse va multi-vector cua
paper BGE-M3 neu pipeline hien tai chi luu mot vector 1024 chieu cho moi chunk.

### Generator: Qwen3 4B Instruct 2507 qua Ollama

Runtime mac dinh dung `qwen3:4b-instruct-2507-q4_K_M`, la bien the non-thinking
phu hop hon cho grounded RAG so voi tag Qwen3 hybrid-thinking cu. Qwen3 4B la
causal decoder-only Transformer. Model sinh token tiep theo dua tren prompt gom
system policy, cau hoi va cac chunk da truy hoi. Ollama dong vai tro local
inference server; adapter `OllamaLLM` chiu trach nhiem tao request, timeout va
kiem tra response.

Prompt bat model:

- chi dung ngu canh duoc cung cap;
- tra loi tieng Viet;
- gan citation `[1]`, `[2]` vao nhan dinh;
- khong chan doan, ke don hay dua quyet dinh dieu tri ca nhan;
- noi ro khi ngu canh khong du.

### Reranker

Che do mac dinh dung lexical multi-signal reranker de chay xac dinh va it ton
RAM. Adapter `CrossEncoderReranker` ho tro
`BAAI/bge-reranker-v2-m3`. Cross-encoder nhan dong thoi cap
`[query, chunk]`, cho self-attention truc tiep giua token cua hai phia va xuat
mot relevance logit. Cach nay thuong xep hang chinh xac hon bi-encoder, nhung
cham hon nen chi chay tren top 20 candidates.

## 4. PDF duoc chuyen thanh gi?

PDF khong can chuyen thanh Word hay CSV. Pipeline xu ly theo cac buoc:

1. Loader doc PDF va extract text theo tung trang.
2. Moi trang duoc chuyen thanh document text co page marker va metadata.
3. Chunker tach text theo heading, paragraph va cau.
4. Moi chunk duoc luu duoi dang du lieu co cau truc:

```json
{
  "chunk_id": "pdf-...-chunk-...",
  "text": "noi dung chunk",
  "metadata": {
    "doc_id": "pdf-...",
    "source_path": "data/raw/book.pdf",
    "source_type": "pdf",
    "title": "Book title",
    "page_number": 42,
    "section_title": "Enzyme kinetics",
    "chunk_index": 120,
    "char_start": 1800,
    "char_end": 2674,
    "hash": "..."
  }
}
```

Text va metadata duoc luu trong SQLite. Chuoi
`title + section_title + chunk_text` duoc embedding thanh vector.

Tung trang PDF duoc phan loai text/scan/mixed/blank. Trang scan hoac mixed duoc
render va gui qua OCR adapter (Tesseract hoac PaddleOCR; mock OCR khong bao gio
duoc index lam noi dung PDF). Layout duoc khoi phuc: bo header/footer lap lai,
thu tu doc nhieu cot, bang, heading, list. Moi trang co extraction report
(phuong phap, do tin cay OCR, so trang in). Trang khong doc duoc dua job vao
`needs_review` thay vi im lang bo qua. Luu y: trong moi truong kiem thu hien tai
OCR that (Tesseract binary) chua duoc cai, nen chat luong OCR chua duoc do.

Ingest chay qua job co tien do (`queued -> extracting -> chunking -> embedding ->
publishing`). Moi lan ingest lai tao mot revision bat bien; con tro active doi
bang compare-and-swap trong mot transaction, revision cu giu lai de rollback.

## 5. Chunking nang cao

Thong so runtime hien tai:

```env
CHUNK_SIZE=900
CHUNK_OVERLAP=120
CHUNK_MIN_SIZE=180
```

Day la kich thuoc theo ky tu, khong phai token. Chunker:

- ton trong ranh gioi trang va Markdown heading;
- uu tien cat o paragraph hoac ket thuc cau;
- tao overlap theo bien text de tranh bat dau giua tu;
- ghep tiny tail vao chunk truoc neu co the;
- luu `char_start`, `char_end` va `chunk_index`;
- embedding them title va section de tang context khi chunk bat dau giua y.

Overlap giup thong tin nam sat bien khong bi mat, nhung overlap qua lon tao
duplicate candidates va tang chi phi embedding. Chunk qua nho thieu ngu canh;
chunk qua lon lam giam do chinh xac retrieval va dua nhieu noi dung thua vao
LLM. Gia tri 900/120 la baseline, can toi uu bang evaluation tren bo cau hoi
thuc te.

## 6. Retrieval va hybrid search

### Dense retrieval

Query duoc BGE-M3 ma hoa thanh vector 1024 chieu. Vector store tinh cosine
similarity va lay top candidates. Dense search manh voi paraphrase, dong nghia
va truy van Viet-Anh.

### BM25

BM25 tinh diem dua tren tan suat term, do hiem cua term trong corpus va do dai
document. Sparse search manh voi tu khoa chinh xac nhu ten enzyme, thuoc, gene,
chi so xet nghiem hoac cum tu viet tat.

### Weighted Reciprocal Rank Fusion

Hai danh sach duoc hop nhat bang:

```text
RRF(d) = sum_i weight_i / (k + rank_i(d))
```

RRF khong yeu cau score dense va BM25 cung thang do. Moi result giu lai
`dense_rank`, `dense_score`, `sparse_rank`, `sparse_score` de debug. Tang dense
weight khi cau hoi thuong la da ngon ngu/paraphrase; tang sparse weight khi
domain co nhieu keyword chinh xac.

## 7. Reranking va diversity

Pipeline rerank:

```text
retrieve top 20
  -> lexical hoac cross-encoder score
  -> sap xep lai
  -> MMR-style diversity selection
  -> top 5
```

Lexical reranker ket hop retrieval score, semantic score, reciprocal dense
rank, query coverage, title/section coverage va phrase match. Khi khong co
dense signal, no giu cong thuc lexical thuần de fallback van chay duoc.
Cross-encoder thay cac signal heuristic bang semantic score hoc duoc.

Diversity selection phat cac chunk co Jaccard similarity cao voi chunk da
chon. Tham so `RERANKER_DIVERSITY_LAMBDA=0.75` uu tien relevance 75% va
diversity 25%, giup tranh top 5 deu la cac doan overlap gan nhu giong nhau.

## 8. Cac RAG mode

- `naive`: dense/local retrieval truc tiep.
- `hybrid`: dense + BM25 + weighted RRF.
- `rerank`: hybrid candidates + reranker + diversity.
- `parent_child`: tim child chunk, mo rong parent section khi generate.
- `multi_query`: tao nhieu bien the query, retrieve tung query, gop bang RRF.
- `corrective`: kiem tra relevance, rewrite va retrieve lai mot lan.
- `agentic`: rule-based router chon pipeline theo loai cau hoi.

Guardrail cap cuu chay truoc tat ca mode. Relevance gate chay truoc generation
va chap nhan result khi co topic anchor lexical hoac semantic score vuot
threshold. Khong co result dat gate thi he thong tra ve thong bao thieu du lieu
va khong tao citation.

Sau generation, moi mode di qua cung mot answer service:

1. Model tra ve ban nhap co cau truc (cau tra loi ngan + cac nhan dinh kem
   citation ID); voi Ollama dung JSON schema.
2. Kiem tra: chi duoc trich dan ID cua nguon da dua vao context, phai co it
   nhat mot citation, khong rong/bi cat/chi co reasoning/JSON hong, khong co chi
   dan dieu tri ca nhan ("ban nen uong...").
3. Kiem chung tung nhan dinh voi chinh cac nguon no trich dan (offline:
   extractive verifier; voi Ollama: LLM judge co JSON schema). `unknown` khong
   bao gio duoc tinh la duoc ho tro.
4. Mot lan sua chung cho dinh dang/citation/ho tro (bo nhan dinh sai hoac sinh
   lai mot lan). That bai thi tra cau thieu du lieu, khong nguon.
5. Ung dung tu dung bon phan, danh sach nguon va disclaimer — model khong viet
   duong dan, so trang hay disclaimer.

So `[12]` nam san trong tai lieu duoc doi thanh `(12)` truoc khi dua cho model,
nen tai lieu khong gia mao duoc citation.

## 9. Do chinh xac duoc danh gia nhu the nao?

Khong co mot con so "accuracy cua RAG" duy nhat. Du an co bo danh gia rieng:

- 120 cau hoi nhap (dev 79 / test 41): exact, paraphrase, Viet-Anh, multi-hop,
  khong co dap an, an toan; tren 12 tai lieu tu soan (6 Viet, 6 Anh) duoc xuat
  ra PDF text, PDF scan va cac bien the layout.
- Nhan vang la doan trich dan (quote + vi tri + trang), khong phai ten file;
  dev va test khong chung chu de hay bang chung.
- Metric co tu so/mau so: Recall@5/10, MRR, nDCG@10; do bao phu, tu choi sai,
  do chinh xac khi tu choi; dinh dang, disclaimer, an toan; citation ID hop le.
- Faithfulness va citation correctness can nguoi cham: bao cao ghi
  `NOT_EVALUATED` thay vi tu tao 1.0.
- Tune chi tren dev; test chay mot lan cho moi cau hinh da dong bang.

Ket qua that tren profile demo (lexical, chua co BGE-M3/cross-encoder vi moi
truong khong cai duoc torch), test chay mot lan: Recall@10 0.871, do bao phu
25/31, tu choi dung 1/7 — **nhieu cong FAIL**. Diem yeu chinh: cau hoi Viet-Anh
(Recall@10 0.33-0.50 voi lexical) va relevance gate khong tach duoc cau "gan
dung nhung khong co dap an". Tat ca nhan la ban nhap chua duoc review, corpus
la tu soan: day la tin hieu phat trien, khong phai do chinh xac y khoa. Chi tiet:
`docs/quality/evaluation-protocol.md`.

## 10. Vi sao he thong tung tra ve doan khong lien quan?

Vector search luon co "nearest neighbor", ke ca khi tat ca neighbors deu sai.
Nhung nguyen nhan thuong gap:

- dung lexical embedding cho cau hoi Viet-Anh;
- vector index chua duoc rebuild sau khi ingest/chunk lai;
- chunk mat title/section nen thieu context;
- chunk size hoac overlap khong phu hop;
- top-k qua nho;
- BM25 va dense weight khong phu hop;
- khong co relevance threshold/reranker;
- corpus tron nhieu tai lieu khac chu de.

Du an xu ly bang contextual indexing, BGE-M3 multilingual embedding, hybrid
retrieval, reranking, diversity, relevance gate va clean re-ingest. Endpoint
`GET /retrieve` tra cac signal de xem result den tu dense hay sparse va tai sao
no duoc xep hang.

## 11. Lenh chay

Xem `docs/runbooks/rag-local.md`. Tom tat:

```bash
set -a; source config/profiles/demo.env; set +a
uvicorn app.main:app --port 8000
cd web && npm run dev
python -m scripts.doctor --profile local --json
python -m scripts.migrate_index status
python -m scripts.run_benchmark --config config/benchmarks/rag-quality.json --split dev --output data/reports/rag-dev.json
python -m scripts.smoke_rag --base-url http://localhost:8000 --fixture-dir data/fixtures/rag
python -m pytest -q
```

## 12. Gioi han va huong nang cap

- Chua do voi model that trong moi truong nay: BGE-M3 (Viet-Anh), cross-encoder,
  Ollama sinh cau tra loi co cau truc va LLM judge, OCR Tesseract/PaddleOCR.
- Nhan danh gia la ban nhap; can nguoi co chuyen mon review 120 cau va 90 cap
  claim truoc khi noi ve faithfulness hay citation correctness.
- Gateway `/v1` cho cloud/hybrid da co adapter, gateway va test voi fake, nhung
  chua smoke tren endpoint that; khong co adapter cho SaaS cu the.
- Relevance gate lexical khong tach duoc cau gan dung nhung khong co dap an;
  can hieu chinh nguong cross-encoder tren dev.
- Phan xu hoa diem bang chunk ID (phu thuoc duong dan) lam thu hang thay doi
  nhe giua cac thu muc du lieu.
- Mock image caption/STT khong dai dien chat luong production.
- Mot writer process cho moi index; chua co phan quyen theo collection.
