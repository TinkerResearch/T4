# Colab

`T4_Getting_Started.ipynb` — installs the Rust toolchain + builds T4 from
source in the notebook, then runs the tensor/autograd/training demo. On a
GPU runtime, the CUDA probe prints real device info; on CPU runtimes it
prints the honest "not available" status.

Publication of a prebuilt wheel (pip install) arrives with Phase 11.
