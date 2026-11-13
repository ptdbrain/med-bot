# Applied NLP execution progress

Plan: docs/superpowers/plans/2026-10-26-applied-nlp.md

- Scope: core Tasks 0–10, with offline adapters for optional dense models; Tasks 11–12 are optional neural extensions, not required to run the applied lab.
- Work in existing feature checkout; preserve all prior changes. No commits/publish.
- Parallel ownership: data/preprocessing/fixtures; recommendation/encoders/tagging; root classification/metrics/artifacts/experiments/CLI/docs.
- Interfaces: TextRecord(id,text,label,group_id,source,synthetic,tags=()); load_records(Path); validate_splits(records,manifest); create_group_split(...); TextCleaner(PreprocessConfig) sklearn transformer.
- Leakage rules: split by group and normalized hash, train-only fit, validation selection, explicit separate final test evaluation.
- Core dependencies are optional and installed via requirements-nlp.txt, not backend requirements. No automatic model downloads.
