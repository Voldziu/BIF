"""The matrix of BIF cells of the paper (section 5) and their hyperparameters."""

from dataclasses import dataclass, field
from typing import Any

from bif.mnist.switch_mnist_featimp import make_parser as make_mnist_parser
from bif.reproduce.criterion import Metric
from bif.run import load_dataset_params, make_parser

SYN_GLOBAL = ["xor", "orange_skin", "nonlinear_additive"]  # Syn1-3
SYN_LOCAL = ["syn4", "syn5", "syn6"]  # Syn4-6
REAL = ["adult_short", "credit"]
REAL_KS = [1, 3, 5]
MNIST_KS = [1, 2, 3, 4, 5]
SYN_NAMES = {
    "xor": "Syn1",
    "orange_skin": "Syn2",
    "nonlinear_additive": "Syn3",
    "syn4": "Syn4",
    "syn5": "Syn5",
    "syn6": "Syn6",
}

# switches that define a variant, applied on top of the dataset entry of params.yml
VARIANTS: dict[str, dict[str, int]] = {
    "global": {"switch_nn": 0, "point_estimate": 1, "kl_term": 0},
    "inst-samp": {"switch_nn": 1, "point_estimate": 0, "kl_term": 1},
    # point estimate without KL (Appendix B.1); with KL the paper's code turns the weights into NaN
    "inst-pe": {"switch_nn": 1, "point_estimate": 1, "kl_term": 0},
    "local-params": {},  # params.yml as is (sampling + KL for adult/credit)
    "local-paper-b1": {"switch_nn": 1, "point_estimate": 1, "kl_term": 0},  # Appendix B.1
}

# hyperparameters of a tabular run (exactly the keys of a params.yml entry)
TAB_KEYS = [
    "point_estimate",
    "switch_nn",
    "kl_term",
    "alpha",
    "batch",
    "epochs",
    "lr",
    "num_Dir_samples",
]
MNIST_KEYS = [
    "batch_size",
    "test_batch_size",
    "classifier_epochs",
    "switch_epochs",
    "classifier_lr",
    "switch_lr",
    "label_a",
    "label_b",
]


@dataclass(frozen=True)
class Cell:
    cell_id: str
    table: str  # "table1", "table2", "mnist"
    dataset: str
    variant: str
    metric: Metric
    ks: list[int] = field(default_factory=list)  # empty for synthetic (MCC, no k)

    @property
    def paper_mode(self) -> str:
        """Paper row the cell is compared with (Table 2 local rows share one reference)."""
        if self.table == "table2":
            return "global" if self.variant == "global" else "local"
        return self.variant

    @property
    def k_values(self) -> list[int | None]:
        """The k of each record: the cell's ks, or a single None for synthetic MCC cells."""
        return list(self.ks) if self.ks else [None]

    @property
    def tunable(self) -> bool:
        return self.table != "mnist"


def build_matrix() -> list[Cell]:
    cells: list[Cell] = []
    for ds in SYN_GLOBAL:
        for v in ("global", "inst-samp", "inst-pe"):
            cells.append(Cell(f"t1/{ds}/{v}", "table1", ds, v, "mcc"))
    for ds in SYN_LOCAL:
        for v in ("inst-samp", "inst-pe"):
            cells.append(Cell(f"t1/{ds}/{v}", "table1", ds, v, "mcc"))
    for ds in REAL:
        for v in ("local-params", "local-paper-b1", "global"):
            cells.append(Cell(f"t2/{ds}/{v}", "table2", ds, v, "acc", list(REAL_KS)))
    cells.append(Cell("t4/mnist/local", "mnist", "mnist", "local", "mnist", list(MNIST_KS)))
    return cells


def select_cells(cells: list[Cell], spec: str) -> list[Cell]:
    """Filter by a comma list of: all, table1, table2, mnist (or table4), a dataset, a cell id."""
    aliases = {"table4": "mnist", "t1": "table1", "t2": "table2", "t4": "mnist"}
    wanted = [aliases.get(s.strip(), s.strip()) for s in spec.split(",") if s.strip()]
    if "all" in wanted:
        return list(cells)
    return [
        c
        for c in cells
        if c.table in wanted or c.dataset in wanted or any(c.cell_id.startswith(w) for w in wanted)
    ]


def base_hparams(cell: Cell) -> dict[str, Any]:
    """Dataset entry of params.yml with the variant switches, or the bif-mnist defaults."""
    if cell.table == "mnist":
        defaults = vars(make_mnist_parser().parse_args([]))
        return {k: defaults[k] for k in MNIST_KEYS}
    params = load_dataset_params(cell.dataset)
    # parser defaults fill keys a params.yml entry may lack (e.g. num_Dir_samples)
    defaults = vars(make_parser().parse_args([]))
    hp = {k: params.get(k, defaults[k]) for k in TAB_KEYS}
    hp.update(VARIANTS[cell.variant])
    return hp
