# RAG evaluation fixtures

`source/` holds twelve short study notes written for this project (6 Vietnamese, 6 English). The content is
synthetic educational text, not clinical guidance, and is free to use here. These Markdown files are the gold
text: `evaluation/corpus/manifest.json` points evidence quotes at character spans in them, and the `<!-- page:N -->`
markers give the page each quote is on.

PDFs are generated, not committed:

```bash
python -m scripts.build_rag_fixtures            # writes data/fixtures/rag/*.pdf and fixtures.json
```

Each source becomes `<name>.text.pdf` (Unicode text, embedded TrueType font) and `<name>.scan.pdf` (image only,
150 dpi). Some sources get one more variant:

| Source | Variant | Expected extraction |
| --- | --- | --- |
| `vi_ho_hap` | `mixed` | page 1 native text, page 2 scan (needs OCR) |
| `en_liver` | `two_column` | native; page 2 laid out in two columns |
| `en_muscle` | `rotated` | scan; page 2 rotated 90 degrees |
| `vi_mien_dich` | `blurred` | scan with blur and noise |
| `en_calcium_bone` | `blank_page` | native; page 3 blank |
| `vi_than_loc` | `encrypted` | rejected as `pdf_encrypted` (password `fixture`) |
| `vi_tuan_hoan` | `corrupt` | rejected as `pdf_corrupt` (truncated file) |

Tables (`vi_than_loc`, `en_acid_base`) and bullet lists (`vi_ho_hap`) come from the sources. The build is
deterministic for a given font; `fixtures.json` records each file's SHA-256 and the source digest. Scan variants
need a real OCR provider (Tesseract or PaddleOCR) to become searchable; the mock OCR never reads them.
