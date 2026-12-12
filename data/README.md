# Data directory

Datasets and the roots mapping. Only this README, `roots.example.json` and `mae_lists/` are versioned.

- `roots.json`: maps the root identifiers of the pack manifests to absolute paths. The packs use `sun` (SUN
  colonoscopy video database) and `polypgen_clean` (PolypGen). Copy `roots.example.json` and edit it.
- `mae_lists/`: file lists of the MAE pretraining corpora (HyperKvasir-unlabeled, artefact-cleaned; ImageNet-1k
  subsets of 99,417 images) and their SHA-256 (`docs/revision/mae_runs.md`).

The common viewport mask of the post hoc analysis (`M_224.npy`, deviation 19) is not versioned. Rebuild it with
`scripts/viewport_black_measure.py` and `scripts/build_viewport_mask.py` (README, "Post hoc analyses"); the
mask used in the article has SHA-256 c320b6d83964efec600002d97b46460d7f8edbb327fa108a9fda079ea0c3e54b.

```json
{
  "sun": "/absolute/path/to/sun",
  "polypgen_clean": "/absolute/path/to/polypgen"
}
```
