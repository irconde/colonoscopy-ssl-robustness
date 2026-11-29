"""Per-frame output CSVs: schema, loader and resampling-unit helper."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

__all__ = [
    "FRAME_OUTPUT_COLUMNS",
    "FrameOutputs",
    "load_frame_outputs",
    "unit_case",
]

# Column order of every per-frame CSV. Missing values are written as empty strings.
#   frame_id     frame identifier of the pack
#   prob         positive-class probability
#   label, pred  ground truth and prediction at the operating threshold
#   case_id      SUN case
#   sequence_id  source video (SUN source case)
#   center_id    acquisition centre when known
#   origin       pack store id
#   morphology   polyp morphology when known
FRAME_OUTPUT_COLUMNS: Tuple[str, ...] = (
    "frame_id",
    "prob",
    "label",
    "pred",
    "case_id",
    "sequence_id",
    "center_id",
    "origin",
    "morphology",
)

Unit = Tuple[str, str]  # (stratum, unit name)


@dataclass
class FrameOutputs:
    path: Path
    frame_ids: List[str]
    probs: np.ndarray
    labels: np.ndarray
    preds: np.ndarray
    columns: Dict[str, List[str]] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.labels.size)

    def col(self, name: str) -> List[str]:
        return self.columns.get(name, [""] * len(self))


def load_frame_outputs(path: Path) -> FrameOutputs:
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        header = list(reader.fieldnames or [])
    columns = {name: [(row.get(name) or "").strip() for row in rows] for name in header}
    return FrameOutputs(
        path=path,
        frame_ids=columns.get("frame_id", []),
        probs=np.asarray([float(v) for v in columns.get("prob", [])], dtype=np.float64),
        labels=np.asarray([int(v) for v in columns.get("label", [])], dtype=np.int64),
        preds=np.asarray([int(v) for v in columns.get("pred", [])], dtype=np.int64),
        columns=columns,
    )


def unit_case(outputs: FrameOutputs, i: int) -> Optional[Unit]:
    """Resampling unit = case, stratified by class."""

    return (f"y{int(outputs.labels[i])}", outputs.col("case_id")[i])


UnitFn = Callable[[FrameOutputs, int], Optional[Unit]]
