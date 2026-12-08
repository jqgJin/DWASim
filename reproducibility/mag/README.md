# ogbn-mag runner

The Table 8 experiments were executed in a Python 3.7.16 environment with PyTorch 1.6.0. See [fit settings](fit_settings.json) for the versions, run seeds, and selected deterministic mixtures. The paper compares two nested reference pools on the same validation subset and chronological test split, not two independent test sets.

Use the downloaded OGB benchmark separately. Pass the directory that contains raw/ and split/time/paper/; the graph is not part of this directory. Both CPU and CUDA are supported by the runner, subject to the PyTorch installation. For a compatible alternative environment on Linux x86_64, use Python 3.7.16, install the appropriate PyTorch 1.13.1 wheel for the host, and then install requirements.txt in this directory. See the [PyTorch archive](https://pytorch.org/get-started/previous-versions/#v1131). The alternative environment is not the run environment used for Table 8.

From the GitHub repository root:

~~~bash
bash reproducibility/mag/smoke.sh cpu
bash reproducibility/mag/run_mag.sh /data/ogbn-mag /scratch/dwasim/mag12 cuda
bash reproducibility/mag/run_mag.sh /data/ogbn-mag /scratch/dwasim/mag24 cuda /scratch/dwasim/mag12
~~~

The second run needs the completed first run as a fourth argument. Use a new output directory for each run. The 24-reference run checks the source hashes, retains the original reference pool, and adds a second set of training-period papers. The saved split manifests and arrays can be validated with the command in the [main run guide](../README.md).

The smoke test uses the included toy generator and two fitting epochs. It exercises preprocessing, fitting, checkpoint reload and evaluation but does not test the scale or quality of the benchmark run. The full 24-reference run generated roughly 9.8 GiB of cached affinities, in addition to graph storage and run outputs. The archived results do not promise identical timing or bitwise predictions across software versions.
