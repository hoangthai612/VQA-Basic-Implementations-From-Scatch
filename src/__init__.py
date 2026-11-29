"""Visual Question Answering (VQA) baseline implementations."""

import os

# Avoid Windows OpenMP abort (OMP: Error #15) when conda MKL and PyTorch both bundle libiomp5md.dll.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

