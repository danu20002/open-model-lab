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

## Private multi-host MVP (requires trusted SSH, not yet deployed)

remote_lab.py adds a pull-based HTTP coordinator with SQLite job storage,
role-specific bearer authentication, finite leases and fencing. It listens
**only on 127.0.0.1** and must never be exposed directly. Keep secrets in a private
shell environment or secure secret manager; each configured role must have a
different random secret of at least 32 characters. The admin secret stays on
the coordinator or the operator's trusted device; workers receive only their own
role secret. Set the appropriate MODELLAB_TOKEN_ADMIN,
MODELLAB_TOKEN_DESKTOP_GPU, MODELLAB_TOKEN_LAPTOP_CPU, or MODELLAB_TOKEN_CLOUD_GPU
environment variable without putting actual values in shell history or source.

From the trusted VM after Python and this source are installed:

    python remote_lab.py serve

No Torch needed for the VM coordinator itself. On each trusted worker, open
an SSH tunnel using its existing approved SSH connection:

    ssh -N -L 8765:127.0.0.1:8765 <trusted-user>@<trusted-vm>

Do not bypass host-key checks. The source can be cloned separately onto the
worker and a role-specific Python environment installed as above. The coordinator
operator queues only explicit jobs:

    python remote_lab.py enqueue test --role laptop-cpu
    python remote_lab.py enqueue train-gpu --role desktop-gpu --steps 1000
    python remote_lab.py status

On the appropriate worker, with the tunnel and role secret active:

    python remote_lab.py work --role laptop-cpu --worker laptop
    python remote_lab.py work --role desktop-gpu --worker desktop

Each worker claims one finite job and exits. One global active job at a time
prevents stale writers from racing a new job; a dead worker blocks further
claims until the lease expires AND an operator verifies it has stopped and
explicitly abandons it using:

    python remote_lab.py abandon <job-id> --confirmed-stopped

Training jobs are independent fresh experiments in unique directories.
Checkpoints are uploaded via the authenticated tunnel with SHA-256 validation,
a 128 MiB artifact limit, and metadata (step, configuration, dataset fingerprint).
The coordinator does not deserialize uploaded PyTorch weights; validate loadability
on the trusted worker and use only trusted artifacts. The matching dataset
snapshot still needs a separate trusted transfer or reproducible collection.
This is not a distributed-gradient training cluster, automatic best-model
promotion system, or a live public service. Copy verified checkpoint + dataset
snapshot to another stopped run before resuming. Colab/Kaggle execution is finite,
depends on provider quotas, and requires permitted connectivity; this project
does not bypass notebook limits. No additional paid infrastructure is enabled.

### First desktop GPU benchmark (~5M parameters)

Queue a bounded benchmark on a trusted CUDA worker, not the work laptop:

    python remote_lab.py enqueue benchmark-5m --role desktop-gpu --steps 20
    python remote_lab.py work --role desktop-gpu --worker desktop

For a single host, use the same job with orchestrate.py instead of remote_lab.py.
Preset: model dimension 256, 6 transformer blocks, 8 heads, 512-token context,
batch size 2. Maximum 20 optimizer updates and 15-minute worker deadline.
No implicit CPU fallback. The worker log records training-only byte tokens/sec
and CUDA peak allocated memory (MiB), excluding evaluation/checkpoint time.
The benchmark saves its own fresh checkpoint, not an overwrite of your previous
model. A short benchmark measures performance and feasibility, not model quality.
The initial CPU test checks parameter count and causality; it does not claim GPU
throughput or memory has been measured.

## Independent checkpoint backup (optional private HF sync)

The separate checkpoint_sync.py process will never start, pause or modify training.
It snapshots the atomic latest.pt, verifies the local checkpoint with
weights_only=True and checks the matching dataset fingerprint and manifest.
Run a local backup first (from the project folder, using your existing torch Python):

    python checkpoint_sync.py --once

To include matching train/val bytes in the ZIP, add --include-data. The default
ZIP contains model/optimizer state and checkpoint metadata only. Raw sources,
other files, tokens and credentials are never included. Private upload refuses
a dataset whose source entries do not match the reviewed public-source manifest.

For optional cloud backup, install Hugging Face Hub into a separate dependency
directory, NOT the live trainer environment. Example PowerShell (use the Python
that already has PyTorch):

    python -m pip install --target .lab/hf-packages huggingface_hub
    $env:PYTHONPATH = (Resolve-Path .lab/hf-packages).Path
    python -c "from huggingface_hub import login; login(add_to_git_credential=False)"
    python checkpoint_sync.py --repo YOUR_ACCOUNT/YOUR_PRIVATE_REPO --include-data

Create/select a private model repo in Hugging Face first, and authenticate using a
fine-grained token with write access only to that repo. Enter it at the official
login prompt, not in chat/source/CLI arguments, or set HF_TOKEN securely through
your secret manager. Existing trainer remains unchanged; start sync separately.
Official docs: https://huggingface.co/docs/huggingface_hub/quick-start#authentication
and https://huggingface.co/docs/huggingface_hub/package_reference/hf_api.

HF model_info must confirm a private repo and exact identity at each upload.
Do not change visibility or grant collaborators access while syncing.
Polls every 15 minutes, takes/uploads at most one version per 30 minutes, and
keeps success/attempt history across restarts. One network attempt per period,
10-minute process cap; failed auth/network leaves local ZIP usable.
Local/remote maximum 12 versions, 128 MiB per ZIP, 2 GiB total. No auto deletion:
once quota is reached, review copies before manually archiving them elsewhere.
Only one sync process; verify old process stopped before removing stale sync.lock.
The queue is not an unlimited archive; model training can continue even if backup
stops at quota. Do not share checkpoint ZIPs unless licensing and privacy reviewed.

## Independent model quality gate (local-only)

Use a separate process, with the same PyTorch Python as the trainer. This command
does not touch the training checkpoint, backup worker, data or training RNG:

    python model_quality.py --once

For periodic evaluations use `python model_quality.py`. It polls at least every
15 minutes, runs at most one evaluation per poll, and requires a locally generated
portable ZIP from checkpoint_sync.py --include-data. It deliberately does not
load arbitrary external weights. It verifies the exact archive member list,
checkpoint SHA-256, matching local train/validation data and model metadata, then
loads weights_only and evaluates sixteen fixed held-out windows (one CPU thread,
batch one). Architectures above the 5M benchmark preset limits are rejected.
Metrics: validation cross entropy, byte-token perplexity, top-1 token accuracy.
This is a small reproducible validation sample, not a comprehensive benchmark.

Look under .lab/quality/<evaluation-group>/latest.json and best.json. A group
matches dataset fingerprint, exact architecture, evaluation protocol and Torch
version; metrics from different groups must not be compared directly. Older
or equal steps never replace latest; any evaluated checkpoint in that same group
may update best when its held-out loss improves
by more than 0.001. Nothing changes the live model or automatically deploys it.
No HF upload, no external network, no public model release. One local worker
at a time; verify the old process is stopped before clearing stale quality.lock.

Training-quality limits: repeating the same corpus can lower training loss while
causing overfitting; it is not new knowledge or a guarantee of useful answers.
Do not compare validation loss across different datasets or evaluation groups.
The latest pointer only identifies the newest evaluated checkpoint in its group;
the best pointer is a validation-loss observation, not a production release,
automatic model promotion, or approval to deploy. Recover by selecting a
verified portable checkpoint and its matching dataset; keep prior trusted
versions until recovery has been tested.

### Optional private quality pointer sync (separate process)

After a verified private checkpoint upload exists, use the same dedicated HF
dependency path and authenticated Python as the backup worker:

    python publish_quality.py --repo YOUR_ACCOUNT/YOUR_PRIVATE_REPO --once

Omit --once for the independent 15-minute publisher. This uploads ONLY the
small JSON pointer records, never model weights, credentials or data. It checks
the exact existing private repo and remote archive LFS SHA-256 before creating
any pointer, reads existing pointers from the verified parent commit, preserves
newer latest/better best, and conditionally commits changes together. Missing
or unverified archives are skipped; conflicts retry on the next poll. It never
changes the trainer, local evaluator, model visibility or stored weights.
No public model release. The publisher is tested against a mocked API.
