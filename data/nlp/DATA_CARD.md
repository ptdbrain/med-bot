# Applied NLP synthetic data card

The datasets in this directory are synthetic, unreviewed educational fixtures for testing the MedTutor applied NLP pipelines. They contain no patient records, clinical decisions, API keys, or external personal data and must not be presented as benchmark results.

Each JSONL record follows `TextRecord`: `id`, `text`, `label`, `group_id`, `source`, `synthetic`, and optional `tags`. `group_id` identifies a template/source family; records in one family must remain in one split. Manifests explicitly list IDs for `train`, `validation`, and `test`. The loader checks required fields, duplicate IDs, and non-blank text. Split validation also checks normalized Unicode/whitespace text hashes to prevent near-duplicate leakage.

Labels are task-specific and intended for learning exercises only. Annotation examples are illustrative and have not been reviewed by a clinical or language annotation panel. Before using public data, add its license, provenance, collection date, filtering, and annotation procedure here and replace the synthetic `source` marker.
