# Data directory

Datasets and the roots mapping. Only this README, `roots.example.json` and `mae_lists/` are versioned.

- `roots.json`: maps the root identifiers of the pack manifests to absolute paths. The packs use `sun` (SUN
  colonoscopy video database) and `polypgen_clean` (PolypGen). Copy `roots.example.json` and edit it.
- `mae_lists/`: file lists of the MAE pretraining corpora (HyperKvasir-unlabeled, artefact-cleaned; ImageNet-1k
  subsets of 99,417 images) and their SHA-256 (`docs/revision/mae_runs.md`).

```json
{
  "sun": "/absolute/path/to/sun",
  "polypgen_clean": "/absolute/path/to/polypgen"
}
```
