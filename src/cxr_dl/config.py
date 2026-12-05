"""Shared constants and training configuration for Part C (M2, M3)."""

from dataclasses import dataclass

SEED: int = 42

CLASSES: tuple[str, ...] = ("good", "noise", "blur", "dark", "jpeg")
CLASS_TO_IDX: dict[str, int] = {label: idx for idx, label in enumerate(CLASSES)}

PROB_COLUMNS: tuple[str, ...] = tuple(f"prob_{label}" for label in CLASSES)
PRED_COLUMNS: tuple[str, ...] = ("path", "true", "pred", *PROB_COLUMNS)
LABEL_COLUMNS: tuple[str, ...] = ("path", "label", "level", "split", "source_id")

VALID_SPLITS: frozenset[str] = frozenset({"train", "val", "test"})
VALID_LEVELS: frozenset[str] = frozenset({"mild", "strong", "-"})

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class TrainConfig:
    """Hyperparameters and runtime settings for M2 / M3 ResNet18 experiments."""

    model_name: str = "M2"
    epochs: int = 15
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 5
    img_size: int = 224
    num_workers: int = 2
    pretrained: bool = True
    seed: int = SEED

    def __post_init__(self) -> None:
        if self.model_name not in ("M2", "M3"):
            raise ValueError(f"Unsupported model_name '{self.model_name}'. Expected 'M2' or 'M3'.")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if self.lr <= 0:
            raise ValueError("lr must be > 0.")
