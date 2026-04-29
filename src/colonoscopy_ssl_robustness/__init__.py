"""Top-level package for colonoscopy-ssl-robustness."""

from colonoscopy_ssl_robustness._compat import ensure_torch_container_abcs

# Ensure compatibility patches are applied as soon as the package is imported.
ensure_torch_container_abcs()

__all__ = [
    "classification",
    "models",
    "polypdb",
    "utils",
]
