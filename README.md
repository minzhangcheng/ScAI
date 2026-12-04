# ScAI - AI-Driven Biomedical Analysis

ScAI is a general-purpose, multi-agent platform for biomedical analysis. It coordinates sequencing analysis, pathology imaging, biochemical indicators, literature research, and human review in one iterative workflow. Models can be configured per agent through OpenAI-compatible endpoints, Google APIs, or local deployments.

**Version**: 0.68.13 | **License**: Apache 2.0

## Core Capabilities

- Multi-agent planning, execution, synthesis, and supervision, coordinated by a Co-PI agent under the user's authority.
- scRNA-seq, snRNA-seq, bulk RNA-seq, pathology images, and biochemical data.
- A research mandate (objective, constraints, red lines, reserved decisions, cohort authorization) with `legacy`, `manual`, or `tiered` autonomy.
- Structured review gates for plans, annotations, directions, batches, rounds, and integration, with a decision log and optional restore from a decision snapshot.
- Host-validated Innovation plan scope against the accepted Round 1 foundation, with a one-shot technical correction and a durable wait when foundation evidence is missing.
- Run budgets for execution cycles, direction rounds, and active execution time.
- Local Jupyter execution with publication-ready figures, a claim/evidence ledger, and integrated reports.
- Optional independent Supervisor review of Co-PI decisions.
- Persistent sessions, portable export/import, browser UI, and Python client.

## Workflow

ScAI begins with broad exploration and annotation, continues with approved downstream analysis directions, integrates evidence across rounds and modalities, and produces final reports. Each analysis plan runs in batches, and each batch is reviewed before the next one starts. Users remain in control at review gates and can pause, resume, redirect, or stop the analysis. Every applied gate answer is recorded with its actor (user, Co-PI, or timer) and mandate version. When a run budget is exhausted, the run waits for an explicit extension, report, or stop decision.

## Docker Quick Start

```bash
docker run -d --name scai \
  -p 3000:3000 \
  -v ./scai-dep:/dep \
  -v ./scai-data:/data \
  ghcr.io/minzhangcheng/scai:latest
```

Open [http://localhost:3000](http://localhost:3000). The `/dep` volume persists dependencies and `/data` persists application data. See the [Administrator Manual](docs/admin-manual.md) for deployment options.

### GPU acceleration for optional analyses

ScAI's shipped analysis stack is CPU-compatible. GPU is not required for the standard Scanpy/AnnData workflow. The main GPU-sensitive optional path is `scvi-tools==1.3.3`, which uses PyTorch for models such as SCVI, SOLO, and SCAR. Those models fall back to CPU, but fitting large single-cell or single-nucleus datasets, or running many training epochs, can be substantially slower without a GPU. With scvi-tools' default `accelerator="auto"`, a visible GPU is selected automatically; otherwise training remains on CPU.

The other bundled analysis packages use the shipped CPU path: Scanpy/AnnData, NumPy/SciPy/Numba/scikit-learn, Leiden/igraph, scvelo/CellRank, Harmony/BBKNN/Scanorama, Scrublet/DoubletDetection, CellTypist, GSEApy/decoupler/pySCENIC, infercnvpy/Squidpy, LIANA/OmniPath, and PyDESeq2. GPU mapping does not automatically accelerate these packages. See the [Administrator Manual](docs/admin-manual.md#gpu-acceleration-for-analysis-methods) for the full classification and verification steps.

If the host has an NVIDIA driver and NVIDIA Container Toolkit, add `--gpus all` when creating the container:

```bash
docker run -d --name scai \
  --gpus all \
  -p 3000:3000 \
  -v ./scai-dep:/dep \
  -v ./scai-data:/data \
  ghcr.io/minzhangcheng/scai:latest
```

GPU access is a creation-time Docker setting; restarting an existing container does not add it. The container must be recreated with the flag, while preserving the existing `/dep` and `/data` volumes and protected secrets.

## Direct Run

```bash
git clone https://github.com/minzhangcheng/ScAI.git scai
cd scai
./start.sh --prod
```

Requirements: the startup script needs Python 3.11 exactly -- it looks for `python3.11`, falls back to a uv-managed 3.11, and refuses any other minor version; the published image is `python:3.11-slim`. Production starts one FastAPI/Uvicorn process on port `3000`, which serves the prebuilt frontend, API, and WebSockets. Node.js 20.19+ or 22.12+ is needed only when that frontend build is missing or stale, and always for `./start.sh --dev`, which keeps the Vite development proxy on `3000` and backend on `8000`. Stop either mode with `./stop.sh`.

## Minimal Usage

1. Open the web UI and complete administrator setup.
2. Configure LLM credentials and models.
3. Create a session, define groups, and upload data.
4. Optionally set the research mandate and autonomy, start analysis, and respond to review gates.
5. Inspect results and the decision log, generate reports, or export the session.

See the [User Guide](docs/user-guide.md) or [中文用户指南](docs/user-guide-cn.md) for the complete walkthrough.

## Python Client

```bash
pip install -e clients/python
```

```python
from scai_client import Client

client = Client(base_url="http://localhost:3000", api_key="scai_your_key_here")
job = client.submit("analysis-config.json")
job.wait()
```

See the [Python client documentation](clients/python/README.md) for authentication, sessions, uploads, analysis, and export/import.

## Documentation

- [User Guide](docs/user-guide.md)
- [中文用户指南](docs/user-guide-cn.md)
- [Administrator Manual](docs/admin-manual.md)
- [管理员手册](docs/admin-manual-zh.md)
- [Technical Handover](docs/HANDOVER.md)
- [Changelog](docs/CHANGELOG.md)
- [Python Client](clients/python/README.md)
- [Third-Party Notices](THIRD_PARTY_NOTICES.md)

## Acknowledgements

The methodological rule corpus in `backend/data/method_rules.yaml` -- the
statistical rules and literature citations ScAI applies to enrichment,
differential-expression and clustering analyses -- is distilled from
[bioSkills](https://github.com/GPTomics/bioSkills) (MIT licence, Copyright (c)
2026 GPTomics). bioSkills targets an R/Bioconductor stack; each rule was
re-expressed for ScAI's Python sandbox, so the Python translations, rule
identifiers and enforcement mechanisms are ScAI's own. No bioSkills source file
is vendored here.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the full MIT licence
text, the exact commit referenced, and the external data resources ScAI fetches
at runtime.

## License

Apache License 2.0

Portions of `backend/data/method_rules.yaml` are derived from MIT-licensed
material; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
