import os

## run tests on CPU so they work on login nodes and never grab a GPU;
## this must be set before jax is imported
os.environ.setdefault("JAX_PLATFORMS", "cpu")
