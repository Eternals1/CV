"""Shared configuration, paths, and constants matching the project proposal."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Default dataset path (can be overridden via CLI --dataset-root)
DEFAULT_DATASET_ROOT = Path(r"C:\Users\LENOVO\Downloads\archive")
DEFAULT_TRAIN_SUBDIR = Path("asl_alphabet_train") / "asl_alphabet_train"
DEFAULT_TEST_SUBDIR = Path("asl_alphabet_test") / "asl_alphabet_test"

HAND_LANDMARKER_MODEL = ASSETS_DIR / "hand_landmarker.task"
SPLIT_MANIFEST_CSV = DATA_DIR / "split_manifest.csv"
DATASET_VERIFICATION_JSON = DATA_DIR / "dataset_verification.json"
MEDIAPIPE_FEASIBILITY_JSON = DATA_DIR / "mediapipe_feasibility.json"
LANDMARKS_CACHE_NPZ = DATA_DIR / "landmarks_cache.npz"

# Deterministic 29 ASL Alphabet classes (26 letters + del, nothing, space)
CLASSES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "del", "nothing", "space",
]
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {label: idx for idx, label in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: label for idx, label in enumerate(CLASSES)}

DEL_CLASS = "del"
NOTHING_CLASS = "nothing"
SPACE_CLASS = "space"
NOTHING_IDX = CLASS_TO_IDX[NOTHING_CLASS]

# Block-based split boundaries (per class, file numbers 1..3000) — Section 5.4
TRAIN_RANGE = (1, 1900)       # 1,900 images/class (63.3%)
BUFFER1_RANGE = (1901, 2000)  #   100 images/class discarded
VAL_RANGE = (2001, 2450)      #   450 images/class (15.0%)
BUFFER2_RANGE = (2451, 2550)  #   100 images/class discarded
TEST_RANGE = (2551, 3000)     #   450 images/class (15.0%)

# ImageNet normalization for MobileNetV3-Small
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
MOBILENET_IMG_SIZE = 224

# Similar-letter groups analyzed in Section 6.3
SIMILAR_LETTER_GROUPS = {
    "fist_group": ["M", "N", "S", "T", "A", "E"],
    "two_finger_group": ["U", "V", "R"],
}

# Reproducibility seeds
DEFAULT_SEED = 42
MLP_SEEDS = [42, 43, 44]

# Real-time benchmark target from Section 6.3 (15 FPS -> ~66.7 ms/frame)
REALTIME_TARGET_FPS = 15.0
REALTIME_TARGET_MS = 1000.0 / REALTIME_TARGET_FPS
