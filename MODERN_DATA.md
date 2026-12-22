# Modern licensed corpus candidates

Run from ModelLab: `python modern_data.py --source gsm8k`, `python modern_data.py --source mbpp` or `python modern_data.py --source dolly`. `--source all` stages each separately. `--offline` validates cached SHA-256 before use. No trainer or active data modification occurs. The manifest records raw and output hashes, upstream revision, attribution, license and split counts. Staged UTF-8 text is deliberately not activated or combined into the running model. A future reviewed ingestion step must tokenize and preserve splits, dedupe across all data sources, and track attribution. Data are not executable, including MBPP code examples.

- GSM8K: OpenAI official train/test; MIT. Official test is never included in train.
- MBPP: Google Research, Austin et al.; root dataset license CC BY 4.0. Official task IDs 1–10 excluded (few-shot prompts); 11–510 test; 511–600 validation; 601–974 train. Tests are not run or copied into training payloads.
- Dolly: Databricks, CC BY-SA 3.0. Deterministic 10% question/context group holdout. Separate candidate; license compatibility/attribution review required before merging or publishing.
- Conservative obvious email/credential/phone filter is not a guarantee of absence of personal information. Review data policy, licenses, and benchmark contamination before promotion. Preserve official licensing notices for redistribution. Pin updates require source review.

Test: `python -m unittest test_modern_data -v`. Tests use synthetic data and no network.

