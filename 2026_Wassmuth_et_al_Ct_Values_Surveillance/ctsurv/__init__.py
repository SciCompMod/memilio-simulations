import os

# Keras on JAX, on the CPU unless JAX_PLATFORMS is set; set before any module imports Keras.
os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
