import csv
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


if "torch" not in sys.modules:  # pragma: no cover - test shim for environments without torch
    sys.modules["torch"] = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: False,
            device_count=lambda: 0,
            get_device_name=lambda idx: "cpu",
        ),
        version=SimpleNamespace(cuda=None),
    )

if "yaml" not in sys.modules:  # pragma: no cover - test shim for environments without PyYAML
    def _safe_load(data):
        if hasattr(data, "read"):
            data = data.read()
        if not data:
            return {}
        return json.loads(data)

    def _safe_dump(obj, stream=None):
        serialized = json.dumps(obj)
        if stream is None:
            return serialized
        stream.write(serialized)

    sys.modules["yaml"] = SimpleNamespace(safe_load=_safe_load, safe_dump=_safe_dump)

from colonoscopy_ssl_robustness.configs.manifests import load_pack


def _write_manifest(
    path: Path,
    fields: list[str],
    splits: dict[str, str],
    roots: dict[str, Path],
    hashes: dict[str, object] | None = None,
    counts: dict[str, object] | None = None,
) -> None:
    manifest: dict[str, object] = {
        "row_schema": {"fields": [{"name": name} for name in fields]},
        "roots": {key: str(value) for key, value in roots.items()},
    }
    manifest.update({split: {"csv": csv_name} for split, csv_name in splits.items()})
    if hashes:
        manifest["hashes"] = hashes
    if counts:
        manifest["counts"] = counts
    path.write_text(json.dumps(manifest))


@pytest.fixture
def root_with_frame(tmp_path: Path) -> Path:
    root_dir = tmp_path / "root"
    root_dir.mkdir()
    (root_dir / "frame.png").write_text("data")
    return root_dir


def test_load_pack_enforces_schema_columns(tmp_path: Path, root_with_frame: Path) -> None:
    train_csv = tmp_path / "train.csv"
    with open(train_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["frame_path", "label", "split", "dataset"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "frame_path": "root/frame.png",
                "label": "0",
                "split": "train",
                "dataset": "demo",
            }
        )

    manifest_yaml = tmp_path / "manifest.yaml"
    _write_manifest(
        manifest_yaml,
        fields=["frame_path", "label", "split", "dataset"],
        splits={"train": "train.csv"},
        roots={"root": root_with_frame},
    )

    pack = load_pack(train=train_csv, manifest_yaml=manifest_yaml)
    paths, labels, meta = pack["train"]
    assert labels == ["0"]
    assert paths[0].name == "frame.png"
    assert meta[0]["split"] == "train"


def test_load_pack_raises_on_missing_schema_column(
    tmp_path: Path, root_with_frame: Path
) -> None:
    train_csv = tmp_path / "train.csv"
    with open(train_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_path", "label", "split"])
        writer.writeheader()
        writer.writerow(
            {
                "frame_path": "root/frame.png",
                "label": "0",
                "split": "train",
            }
        )

    manifest_yaml = tmp_path / "manifest.yaml"
    _write_manifest(
        manifest_yaml,
        fields=["frame_path", "label", "split", "dataset"],
        splits={"train": "train.csv"},
        roots={"root": root_with_frame},
    )

    with pytest.raises(ValueError, match="dataset"):
        load_pack(train=train_csv, manifest_yaml=manifest_yaml)


def test_load_pack_rejects_split_leak(tmp_path: Path, root_with_frame: Path) -> None:
    val_csv = tmp_path / "val.csv"
    with open(val_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["frame_path", "label", "split", "dataset"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "frame_path": "root/frame.png",
                "label": "0",
                "split": "train",  # Incorrect split value
                "dataset": "demo",
            }
        )

    manifest_yaml = tmp_path / "manifest.yaml"
    _write_manifest(
        manifest_yaml,
        fields=["frame_path", "label", "split", "dataset"],
        splits={"val": "val.csv"},
        roots={"root": root_with_frame},
    )

    with pytest.raises(ValueError, match="Split value mismatch"):
        load_pack(val=val_csv, manifest_yaml=manifest_yaml)


def test_load_pack_detects_hash_mismatch_for_split_keyed_hashes(
    tmp_path: Path, root_with_frame: Path
) -> None:
    train_csv = tmp_path / "custom_train.csv"
    fieldnames = ["frame_path", "label", "split", "dataset"]
    with open(train_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "frame_path": "root/frame.png",
                "label": "0",
                "split": "train",
                "dataset": "demo",
            }
        )

    original_digest = hashlib.sha256(train_csv.read_bytes()).hexdigest()

    manifest_yaml = tmp_path / "manifest.yaml"
    _write_manifest(
        manifest_yaml,
        fields=fieldnames,
        splits={"train": "custom_train.csv"},
        roots={"root": root_with_frame},
        hashes={"train": original_digest},
    )

    # Corrupt the CSV after the manifest has been written.
    with open(train_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "frame_path": "root/frame.png",
                "label": "1",  # Different label to change the digest
                "split": "train",
                "dataset": "demo",
            }
        )

    with pytest.raises(ValueError, match="SHA256 mismatch"):
        load_pack(train=train_csv, manifest_yaml=manifest_yaml)


def test_load_pack_resolves_store_root_when_path_missing_root(tmp_path: Path) -> None:
    dataset_root = tmp_path / "sun_root"
    image_dir = dataset_root / "images"
    image_dir.mkdir(parents=True)
    frame_path = image_dir / "frame.png"
    frame_path.write_text("data")

    train_csv = tmp_path / "train.csv"
    fieldnames = ["frame_path", "label", "store_id"]
    with open(train_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "frame_path": "images/frame.png",
                "label": "1",
                "store_id": "sun",
            }
        )

    manifest_yaml = tmp_path / "manifest.yaml"
    _write_manifest(
        manifest_yaml,
        fields=fieldnames,
        splits={"train": "train.csv"},
        roots={"sun": dataset_root},
    )

    pack = load_pack(train=train_csv, manifest_yaml=manifest_yaml)
    resolved_paths, labels, _ = pack["train"]
    assert labels == ["1"]
    assert resolved_paths == [frame_path]


def test_load_pack_accepts_canonical_label_aliases(
    tmp_path: Path, root_with_frame: Path
) -> None:
    train_csv = tmp_path / "train.csv"
    with open(train_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["frame_path", "label", "split", "dataset"]
        )
        writer.writeheader()
        writer.writerow(
            {
                "frame_path": "root/frame.png",
                "label": "1",
                "split": "train",
                "dataset": "demo",
            }
        )

    manifest_yaml = tmp_path / "manifest.yaml"
    _write_manifest(
        manifest_yaml,
        fields=["frame_path", "label", "split", "dataset"],
        splits={"train": "train.csv"},
        roots={"root": root_with_frame},
        counts={"train": {"label_counts": {"pos": 1, "neg": 0}}},
    )

    pack = load_pack(train=train_csv, manifest_yaml=manifest_yaml)
    labels = pack["train"][1]
    assert labels == ["1"]


def test_load_pack_rejects_when_rows_removed(tmp_path: Path, root_with_frame: Path) -> None:
    train_csv = tmp_path / "train.csv"
    fieldnames = ["frame_path", "label", "split", "dataset"]
    with open(train_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "frame_path": "root/frame.png",
                "label": "0",
                "split": "train",
                "dataset": "demo",
            }
        )

    manifest_yaml = tmp_path / "manifest.yaml"
    _write_manifest(
        manifest_yaml,
        fields=fieldnames,
        splits={"train": "train.csv"},
        roots={"root": root_with_frame},
        counts={"train": {"frames": 1, "label_counts": {"0": 1}}},
    )

    # Remove the single row so the file no longer matches the manifest counts.
    with open(train_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

    with pytest.raises(ValueError, match="row count mismatch"):
        load_pack(train=train_csv, manifest_yaml=manifest_yaml)


def test_load_pack_rejects_when_rows_added(tmp_path: Path, root_with_frame: Path) -> None:
    train_csv = tmp_path / "train.csv"
    fieldnames = ["frame_path", "label", "split", "dataset"]
    with open(train_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "frame_path": "root/frame.png",
                "label": "0",
                "split": "train",
                "dataset": "demo",
            }
        )

    manifest_yaml = tmp_path / "manifest.yaml"
    _write_manifest(
        manifest_yaml,
        fields=fieldnames,
        splits={"train": "train.csv"},
        roots={"root": root_with_frame},
        counts={"train": {"frames": 1, "label_counts": {"0": 1}}},
    )

    with open(train_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(
            {
                "frame_path": "root/frame.png",
                "label": "0",
                "split": "train",
                "dataset": "demo",
            }
        )

    with pytest.raises(ValueError, match="row count mismatch"):
        load_pack(train=train_csv, manifest_yaml=manifest_yaml)


def test_load_pack_rejects_when_label_counts_disagree(
    tmp_path: Path, root_with_frame: Path
) -> None:
    train_csv = tmp_path / "train.csv"
    fieldnames = ["frame_path", "label", "split", "dataset"]
    with open(train_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "frame_path": "root/frame.png",
                "label": "0",
                "split": "train",
                "dataset": "demo",
            }
        )

    manifest_yaml = tmp_path / "manifest.yaml"
    _write_manifest(
        manifest_yaml,
        fields=fieldnames,
        splits={"train": "train.csv"},
        roots={"root": root_with_frame},
        counts={"train": {"frames": 1, "label_counts": {"0": 1}}},
    )

    # Flip the label to violate the expected label breakdown without changing row count.
    with open(train_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "frame_path": "root/frame.png",
                "label": "1",
                "split": "train",
                "dataset": "demo",
            }
        )

    with pytest.raises(ValueError, match="label count mismatch"):
        load_pack(train=train_csv, manifest_yaml=manifest_yaml)

