# DWASim experiment reproducibility

This directory accompanies *DWASim: Dynamic Weight Adjustment Similarity Method between Interactive Entities and Their Connectivity*. It contains the benchmark implementation, revision experiments, experiment settings, ordered split identifiers, and reported results. Download the source benchmarks separately from [HGB](https://github.com/THUDM/HGB) and the [Open Graph Benchmark](https://ogb.stanford.edu/docs/nodeprop/#ogbn-mag). This directory does not redistribute raw graphs, node labels and features, fitted checkpoints, affinity caches, training logs, or individual predictions.

| Material | Location |
|---|---|
| ACM, DBLP and IMDB source, preparation and evaluation | [hgb](hgb/) and its [run guide](hgb/docs/RUNNING.md) |
| Matched outer splits, sampled HAN, fusion objectives and path perturbation | [hgb_revision](hgb_revision/) |
| ogbn-mag preprocessing, fitting, and evaluation | [mag](mag/) |
| Ordered split IDs and ogbn-mag source fingerprints | [splits](splits/) |
| ogbn-mag reference settings and selected deterministic mixtures | [fit settings](mag/fit_settings.json) |
| Article tables and the run-level metrics used for Table 8 | [results](results/) |

## ACM, DBLP, and IMDB

Use a separate Python 3.10 environment and the dependencies in [hgb/requirements.txt](hgb/requirements.txt). The archived dependency versions are in [requirements-lock.txt](hgb/requirements-lock.txt). From a terminal at the repository root, use a fresh writable workspace outside the checkout, for example on Bash:

~~~bash
export DWASIM_WORKDIR=/absolute/path/to/new-hgb-workspace
python -m pip install -r reproducibility/hgb/requirements.txt
~~~

Arrange the raw datasets inside that workspace as specified in [DATASETS.md](hgb/docs/DATASETS.md). Prepare and run:

~~~bash
python reproducibility/hgb/prepare_data.py --dataset all
python reproducibility/check_records.py --hgb-workspace "$DWASIM_WORKDIR"
python reproducibility/hgb/run_experiments.py main --dataset all --splits 10 --bootstrap-iterations 2000
python reproducibility/hgb/run_experiments.py imdb --folds 4 --seed 20260805 --bootstrap-iterations 2000
~~~

The standard main run covers ACM and DBLP (Table 2); the IMDB run is separate (Table 3). The [full HGB run guide](hgb/docs/RUNNING.md) gives the remaining commands and dependencies for the path-fusion and calibration controls (Table 5), half- versus complete-profile comparisons (Table 6), and runtime protocol (Table 7). Run timing measurements on an otherwise idle machine; absolute times depend on the hardware and environment.

The converter preserves the released train/test partitions. The ordered identifiers used for the article are in [splits/hgb](splits/hgb/). For ACM and DBLP, ten inner stratified 80/20 partitions use seeds 20250803 through 20250812, and the five outer stratified 80/20 partitions use seeds 20260910 through 20260914. IMDB uses four iterative multilabel folds and seed 20260805. Quarter-step grids and tie handling are defined in the implementation. The revision controls use only the labeled training pool.

For the matched revision experiments (Table 4 and the path-identity control), keep the same workspace and run the following **after** the benchmark preparation and the ACM/DBLP main run have created the complete-profile caches:

~~~bash
python reproducibility/hgb_revision/paired_revision.py
python reproducibility/hgb_revision/uniform_candidate.py
python reproducibility/hgb_revision/retrieval_floor.py
python reproducibility/hgb_revision/attention_revision.py
python reproducibility/hgb_revision/path_identity.py ACM
python reproducibility/hgb_revision/path_identity.py DBLP
python reproducibility/hgb_revision/path_identity_summary.py
~~~

The revision programs write into the workspace's revision_runs directory. Use a new workspace to avoid mixing derived files from different runs. Downstream controls check the fingerprints of their locally generated inputs. These programs do not require downloading the archived predictions. For the path perturbation protocol and fixed settings, see [PROTOCOL.md](hgb_revision/PROTOCOL.md).

## ogbn-mag (Table 8)

Download the OGB data separately. The data directory passed to the runner must contain the extracted archive structure, including raw/ and split/time/paper/. The runner records the source-file fingerprints and checks their consistency when extending the reference pool. The original runs used Python 3.7.16 and PyTorch 1.6.0; see [the MAG guide](mag/README.md) for a compatible setup and smoke test. The 1.13.1 wheel described there is an alternative setup, not the version used for Table 8. Do not use the HGB lock file for this experiment.

Run from the repository root using Bash:

~~~bash
bash reproducibility/mag/smoke.sh cpu
bash reproducibility/mag/run_mag.sh /absolute/path/to/ogbn-mag /absolute/path/to/new-mag12 cuda
bash reproducibility/mag/run_mag.sh /absolute/path/to/ogbn-mag /absolute/path/to/new-mag24 cuda /absolute/path/to/new-mag12
python reproducibility/check_records.py --mag12 /absolute/path/to/new-mag12 --mag24 /absolute/path/to/new-mag24
~~~

Select cuda only if the installed PyTorch build can use the GPU. The second run extends the completed first run. Both use 2,048 validation papers and all 41,939 chronological test papers. The 12- and 24-per-venue budgets contain 4,188 and 8,376 ordered reference papers, respectively. The protocol seed is 4732924, and neural fitting uses seeds 4732924, 4732925 and 4732926 with 40 epochs. The original input fingerprints, split settings, and ordered IDs are in [splits/ogbn-mag](splits/ogbn-mag/). The [fit settings](mag/fit_settings.json) document the reference runs; the runner selects weights and trains models afresh. Record the software versions and compare metrics at the published precision rather than expecting identical timing or bitwise results across environments.

## Checking splits and summarizing a new run

With NumPy installed, the following command checks the included IDs and manifests without downloading a dataset:

~~~bash
python reproducibility/check_records.py
~~~

After completing both ogbn-mag runs, append `--table8` to the two-workspace check above to print the Table 8 summary from your locally generated metrics. The summary uses the primary seed for deterministic rows and averages all three fitting seeds for the gradient-fitted mixture, structural MLP, and sampled HAN.

The [results archive](results/) provides the article's numerical tables and the full-precision ogbn-mag metrics used to calculate Table 8. To regenerate additional evaluation outputs, follow the run instructions above.
