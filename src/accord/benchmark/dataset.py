"""The fixed paper splits. The extended comparison adds development tasks only."""

import csv
from dataclasses import dataclass
from pathlib import Path

from .io import load_task


@dataclass(frozen=True)
class Task:
    task_id: str
    split: str
    family: str
    workflow: str
    control: bool
    path: Path

    def load(self):
        return load_task(self.path)

    @property
    def core(self):
        return self.split == "development" and not self.control and self.workflow != "controls"


def tasks(split="all", root=Path("data")):
    with (root / "tasks.csv").open() as stream:
        for row in csv.DictReader(stream):
            path = root / row["split"] / row["family"] / (row["task_id"] + ".json")
            item = Task(**{**row, "control": bool(int(row["control"]))}, path=path)
            if (
                split in {"all", item.split}
                or split == "main"
                and item.split != "extended"
                or split == "core"
                and item.core
                or split == "expanded"
                and item.split in {"development", "extended"}
            ):
                yield item
