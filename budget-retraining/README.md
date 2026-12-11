# Retraining under a budget and deployment delay

Code, results and IEEE LaTeX source for the paper.

## Layout
    src/        config, data, models, policies, simulator + oracle, experiments, analysis, pipeline
    tests/      oracle vs brute force, budget/delay constraints, no early deployment
    results/    CSV outputs behind every table and figure
    paper/      main.tex, refs.bib, generated tables and figures, main.pdf
    data/       download script and checksums (datasets are not bundled)

## Reproduce
    pip install -r requirements.txt          # Python 3.13 was used
    sh data/download.sh
    python -m pytest -q tests
    OMP_NUM_THREADS=1 python -m src.run_experiments    # about 9 minutes on 2 vCPUs
    OMP_NUM_THREADS=1 python -m src.pipeline --validate
    python -m src.analyze
    cd paper && latexmk -pdf main.tex

## Pipeline demo (no datasets needed)
    python -m src.pipeline --smoke --out pipeline_run

## Honest status
* `.github/workflows/ci.yml` and `Dockerfile` are provided but have NOT been executed.
* MLflow logging is used only if MLflow is installed; this path has NOT been tested.
  The reported runs log to JSON lines.
* Latency numbers depend on the machine; accuracy results reproduced exactly on a rerun.
* `paper/IEEEtran.cls` is version 1.7a from a public GitHub copy. Overleaf and recent
  TeX distributions ship 1.8b; delete the local copy to use it (page layout may shift).
