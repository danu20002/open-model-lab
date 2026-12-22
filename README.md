# ModelLab

An educational, locally runnable model training lab. The first model is MiniGPT,
a small randomly initialized byte-level causal Transformer, not a production chatbot.
Only use devices, datasets and compute you are authorized to use.

## Install

Use Python 3.10+ and choose the official PyTorch build for your platform
(https://pytorch.org/get-started/locally/). Example CPU install:

    python -m venv .venv
    # Windows: .venv\Scripts\Activate.ps1
    # Linux: source .venv/bin/activate
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

Run the causal model test:

    python test_model.py

## Data and training

sources.json declares six reviewed Gutenberg sources. prepare_data.py downloads
the books, cleans and deduplicates them, and freezes train/validation snapshots.
For additional sources, review actual rights and attribution first; use an explicit
Gutenberg or HTTPS text URL, or a .txt under data/approved-local. No arbitrary
crawling, private/employer data, or unreviewed sources. See sources.json and code
for fields, limits and license references.

    python prepare_data.py
    python train_gpt.py --steps 1000 --device auto
    python train_gpt.py --generate --prompt "The " --tokens 120

The trainer checkpoints every 100 steps or 30 seconds; Ctrl+C saves the last
completed step. Re-run to resume. Dataset is frozen unless you explicitly run
--refresh-data --accept-new-data after reviewing the new snapshot. A changed
validation dataset invalidates comparison with old validation loss.
Do not start a separate writer against the same run-directory.

## Local orchestration

The CLI has a SQLite queue, transactional job claims, worker heartbeats, finite
step/time limits, fixed approved job types (no arbitrary shell commands),
local logs, and SHA-256 checked checkpoint artifacts. Start with:

    python orchestrate.py enqueue test --role laptop-cpu
    python orchestrate.py work --role laptop-cpu --worker local
    python orchestrate.py status

Other job types: prepare (downloads source data), train-smoke (1-20 CPU steps),
train-gpu (1-1000 CUDA steps, one-hour time limit; separate fresh experiment for
each job). The worker processes one explicitly queued job and exits; no
continuous training or remote shell service is enabled. Use the trainer CLI
directly for continuation of a chosen checkpoint. Each artifact includes model
configuration, data fingerprint, step, and hash as well as model/optimizer data.
Interrupted jobs are not auto-reclaimed; verify the process stopped and create a
new job. Queue and artifacts are private local runtime state under .lab.

## Device assignments (planned; remote execution is not yet live)

| Role | Responsibility |
|---|---|
| desktop-gpu | Primary training on personal RTX 4060; CUDA availability and resource usage must be benchmarked |
| laptop-cpu | Small causal tests, rights-reviewed data collection and smoke training only on authorized hardware |
| oci-coordinator | Future job metadata + scheduling; no heavy training, no deployment until trusted SSH access and service capacity are verified |
| cloud-gpu | Finite Kaggle/Colab sessions within current provider quotas |

Use the local SQLite database only on its originating host. **Do not share SQLite
over NFS/Internet or run multi-host concurrent writes.** A future authenticated
coordinator and single-writer checkpoint registry will support remote leases;
for now, transfer snapshots/checkpoints deliberately between stopped runs.
Copy the complete matching data/snapshots/<dataset-id> folder and gpt-run/latest.pt
(or validated .lab artifact), verify hash, then resume with the same architecture.
An old running.lock after a crash must not be removed until the process is confirmed stopped.

## Roadmap

1. Benchmark a ~5M parameter model with more diverse rights-reviewed data, optimized
   attention, subword tokenization, precision options and reproducible evaluation.
2. Private object storage and authenticated pull-based workers with safe leases.
3. Publish evaluated source and weights with provenance and a model card after review.
4. Image diffusion and video experiments as separate model families, after user approval.

Runtime data, secrets, .venv, trained weights and credentials must never be committed.
No cloud deployment, paid resources, or public model releases are configured.
