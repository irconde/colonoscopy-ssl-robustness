# MAE ViT-B/16 encoders used in the revision

## Pretraining recipe (runs 1-4)

All four runs use the same arguments; only the corpus and the seed change. Command:
`scripts/pretrain/launch_mae.sh CORPUS_ROOT SEED OUT_DIR [GPU]`.

| Argument | Value |
|---|---|
| model | mae_vit_base_patch16 (ViT-B/16 encoder, 8-block decoder) |
| epochs / warm-up | 400 / 40 |
| batch_size x accum_iter | 128 x 2 (effective 256), 1 GPU |
| blr / lr / min_lr | 1e-3 / 1e-3 (set explicitly) / 0 |
| weight_decay | 0.05 |
| mask_ratio | 0.75 |
| norm_pix_loss | False |
| input_size | 224 (RandomResizedCrop scale 0.2-1.0, bicubic; horizontal flip) |
| precision | AMP; TF32 on for matmul and cuDNN |
| data loading | ImageFolder, `--no_train_dir`, 8 workers, pin_mem, drop_last (776 iterations per epoch) |
| checkpoints | every 10 epochs and every 15 min, last 5 kept plus every 50 epochs |
| environment | torch 2.4.1+cu121, timm 0.3.2 (MAE pretraining environment), NVIDIA RTX 6000 Ada |
| code | pretraining code of this repository, equivalent to commit ff10f8a |

## Encoders

| Encoder (config) | Corpus | Corpus list (`data/mae_lists/`) | Seed | Wall-clock | Final train loss (epoch 399) | Checkpoint SHA-256 |
|---|---|---|---|---|---|---|
| SSL-colon-s0 (`ssl_colon_s0`) | HyperKvasir-unlabelled, artefact-cleaned, 99,417 images | `hyperkvasir_unlabeled.txt` | 0 | 17 h 54 min | 0.0872 | 26b296477318e5e19f68ae876824ab716d2c100cf9f2646e77e3015cc572357f |
| SSL-colon-s1 (`ssl_colon_s1`) | same | same | 1 | 17 h 48 min | 0.0867 | 11fc70339bc8eb6b0d640b9dbd44c0a261a95e13ba251e33d5cdcbe0b5b3ba9f |
| SSL-imnet-99k-s0 (`ssl_imnet_99k_s0`) | ImageNet-1k train, class-stratified subset of 99,417 images, subset seed 99417 | `imagenet_99k_seed99417.txt` | 0 | 17 h 52 min | 0.2803 | 964089f643ddf3bd3d4cd883a821ae74bb6f5226c483801a693680611504c328 |
| SSL-imnet-99k-s1 (`ssl_imnet_99k_s1`) | ImageNet-1k train, class-stratified subset of 99,417 images, subset seed 29 | `imagenet_99k_seed29.txt` | 1 | 18 h 47 min | 0.2794 | 58bb3e2817d3e57b41ae9d6e25e13f7f86a8505a7ab34e50a8eb57dd0b3e3e0d |
| SSL-colon (`ssl_colon`, submitted) | HyperKvasir-unlabelled, preprocessed set not kept (see below) | - | 0 | not recorded | not recorded | faf5d0b1c67eeaf3ab333fc4dd0da23b3d294d998aa946a150ac59cf1d1d728f |
| SSL-imnet (`ssl_imnet`) | ImageNet-1k (official MAE release, encoder only, `mae_pretrain_vit_base.pth`) | - | - | - | - | aec5f0b68e5f3193a00b07bc65a37440db549c15b36b8bea242606cc40c4bc5d |
| SSL-colon-SSL4GIE (`ssl_colon_ssl4gie`) | HyperKvasir-unlabelled (Sanderson and Matuszewski, SSL4GIE release, CC BY-NC 4.0) | - | 0 | - | - | 3c2e611196a2ad069f5b9333090cd3157a874c28d4b547c4185e1734da8247b5 |

The two SSL-imnet-99k subsets share 7,799 of their 99,417 images.

### Corpora

- **HyperKvasir-unlabelled, artefact-cleaned.** Official `hyper-kvasir-unlabeled-images.zip`
  (29,402,908,886 bytes, SHA-256 684d0bbdfd41eefeece7e72c94a2ada2cff83105248dd3da93e8f91218b3ad21),
  99,417 JPEG files, cleaned with `polypdb.clean_hyperkvasir_unlabeled` from polyp-db-analysis
  (bottom-left viewport and OCR-detected text masked, borders and padding cropped; no
  deduplication). The SHA-256 of every cleaned image is listed in polyp-db-analysis,
  `docs/hyperkvasir_unlabeled/hyperkvasir_unlabeled_r_sha256.csv.gz` (list SHA-256
  d9ad754e868aabcc41663b41b27c64778c7fa4662a93c3dc65b59cc8a5782b25). The corpus root is a directory
  with a single subdirectory `images/` holding the 99,417 files.
- **ImageNet-1k 99k subsets.** `scripts/imagenet_parquet_to_folders.py` (Hugging Face
  ILSVRC/imagenet-1k train shards to `<synset>/<name>.JPEG`, 1,281,167 images), then
  `scripts/make_imagenet_subset.py --seed {99417,29}` (417 classes with 100 images and 583 with 99).
- `data/mae_lists/SHA256SUMS` holds the SHA-256 of the list files (the seed-2 list was added for the s2
  runs below).

### Third run, s2 (deviation 20)

`scripts/run_s2_pretrain.sh` pretrains seed 2 of the four SSL arms: `mae_sslcolon_r_s2` and
`mae_imnet_matched_s2` with the arguments of runs 1-4, `mae_hyperkvasir_rcp_s2` and `mae_imagenet99k_rcp_s2`
with those of the recipe runs (`phase3_plan.md`, section 7), all through `scripts/pretrain/launch_mae.sh`,
keeping the checkpoints of epochs 99, 199, 299 and 399. The ImageNet s2 runs share a new subset,
`scripts/make_imagenet_subset.py --seed 2` (`imagenet_99k_seed2.txt`, SHA-256
9ef3874cc22067555149f825245ccadd3c4d7560ab15f680ef58148e6a23eb86; `subset_list.csv` SHA-256
f6542ded45038787547830c41ceb234958a6ab585485d1786bc810f49f93d82b; 417 classes with 100 images and 583 with
99). It shares 7,640 images with the seed-99417 subset and 7,746 with the seed-29 subset.

| Encoder (config) | Run | Recipe | Wall-clock (training time) | Final train loss (epoch 399) | Checkpoint SHA-256 |
|---|---|---|---|---|---|
| SSL-colon-s2 (`ssl_colon_s2`) | `mae_sslcolon_r_s2` | runs 1-4 | 22 h 07 min (21 h 18 min)* | 0.0867 | f1ae656704e82354d3119255197ddf7eca144d62fdfa89b086a6fd1cd865b35c |
| SSL-imnet-99k-s2 (`ssl_imnet_99k_s2`) | `mae_imnet_matched_s2` | runs 1-4 | 19 h 49 min (19 h 00 min)* | 0.2804 | 3c2f026a20268d314967ad897f7b012c807c35643c8a61e87b26154bfab520b3 |
| SSL-colon-rcp-s2 (`ssl_colon_rcp_s2`) | `mae_hyperkvasir_rcp_s2` | recipe runs | 18 h 27 min | 0.1605 | 58d844474b5654eb1367bc7e0afb103f38de8728b0d0254c45b3711235700fe3 |
| SSL-imnet-99k-rcp-s2 (`ssl_imnet_99k_rcp_s2`) | `mae_imagenet99k_rcp_s2` | recipe runs | 17 h 29 min | 0.4337 | 30296b22342fa39643bbe367dfd5c1d6a7c75c3944b690b781adad3b460f40ca |

\* Power cut on 2026-12-09 at about 08:36 CET; the runs were restarted at 09:25 CET (`deviations.md`,
deviation 20). Wall-clock is from launch to the epoch-399 checkpoint; training time excludes the 49 minutes
without power. SSL-colon-s2 resumed from the end of epoch 299 (its newest checkpoint, epoch 378, was truncated
by the cut), so epochs 300-378 were run twice (about 3.5 h); SSL-imnet-99k-s2 resumed from the save written
during epoch 353 and continued at epoch 354. The baseline pair (2026-12-08 15:45 to 2026-12-09) and the
recipe pair (2026-12-09 13:52 to 2026-12-10) ran one run per GPU, as for runs 1-4.

## Stored arguments of the other encoders

- **SSL-colon (submitted).** Same recipe as runs 1-4 (batch 128 x accum_iter 2, blr = lr = 1e-3,
  400 epochs, warm-up 40, norm_pix_loss False, seed 0, AMP), single GPU, resumed from the epoch-99
  checkpoint (start_epoch 100). `data_path` was a preprocessed HyperKvasir-unlabelled directory that
  was not kept; the artefact-cleaned corpus above is its reconstruction. Environment of that run:
  torch 1.9 era (`torch._six`), timm 0.3.2.
- **SSL-colon-SSL4GIE.** batch_size 128 on 6 GPUs, accum_iter 1 (effective 768), blr 1.5e-4,
  lr 4.5e-4, min_lr 0, warm-up 40, 400 epochs, weight_decay 0.05, mask_ratio 0.75,
  **norm_pix_loss True**, input 224, seed 0, data_path `~/hyper-kvasir-unlabeled-images` (no
  artefact cleaning documented). It is therefore not the same recipe as runs 1-4.
- **SSL-imnet.** Official encoder-only release; no arguments stored in the file.

## Reproduction check of the ported code

`scripts/pretrain/launch_mae.sh` with seed 0 on the HyperKvasir corpus, 2 epochs (epochs 0 and 1 are
inside the 40-epoch warm-up, so the learning rate does not depend on the total number of epochs),
same GPU model, compared with the train log of SSL-colon-s0:

| Epoch | Mean train loss, SSL-colon-s0 | Mean train loss, ported code |
|---|---|---|
| 0 | 0.7960673408563604 | 0.7960673408563604 |
| 1 | 0.2393480595969355 | 0.2393480595969355 |

The two runs are bit-identical over these epochs. `scripts/make_imagenet_subset.py` with seed 99417
and seed 29 reproduces the file lists `imagenet_99k_seed99417.txt` and `imagenet_99k_seed29.txt`
exactly; the seed-99417 `subset_list.csv` has SHA-256
2d987bb096b9c2f0a72be1337282d66a1e176eb4fb7de047cb4a7211230a5030 and the seed-29 one
d0d038d7cbf58096932949bb9b3f375c9abff228fda67f3fd5e48a400d301a37.
