from .rotation import (
    DEFAULT_ROUNDS,
    DEFAULT_TARGET_DURATION_MS,
    MAX_ROUNDS,
    MIN_ROUNDS,
    CostEvaluation,
    CostPolicy,
    CostRotationManager,
    LoginResult,
    RotationManager,
    RotationStats,
    benchmark_cost,
    checkpw_and_upgrade,
    configure_rotation,
    cost_of_hash,
    evaluate_cost,
    extract_cost,
    get_rotation_manager,
    get_rotation_stats,
    get_stats,
    hash_cost,
    is_bcrypt_hash,
    login,
    needs_rehash,
    needs_upgrade,
    recommend_rounds,
    reset_rotation_stats,
    rotate_hash,
    rotate_if_needed,
    rotation_stats_snapshot,
    set_rotation_manager,
    upgrade,
    upgrade_hash,
    verify_and_upgrade,
)

__all__: list[str] = [
    "DEFAULT_ROUNDS",
    "DEFAULT_TARGET_DURATION_MS",
    "MAX_ROUNDS",
    "MIN_ROUNDS",
    "CostEvaluation",
    "CostPolicy",
    "CostRotationManager",
    "LoginResult",
    "RotationManager",
    "RotationStats",
    "__author__",
    "__copyright__",
    "__email__",
    "__license__",
    "__summary__",
    "__title__",
    "__uri__",
    "__version__",
    "benchmark_cost",
    "checkpw",
    "checkpw_and_upgrade",
    "configure_rotation",
    "cost_of_hash",
    "evaluate_cost",
    "extract_cost",
    "gensalt",
    "get_rotation_manager",
    "get_rotation_stats",
    "get_stats",
    "hash_cost",
    "hashpw",
    "is_bcrypt_hash",
    "kdf",
    "login",
    "needs_rehash",
    "needs_upgrade",
    "recommend_rounds",
    "reset_rotation_stats",
    "rotate_hash",
    "rotate_if_needed",
    "rotation_stats_snapshot",
    "set_rotation_manager",
    "upgrade",
    "upgrade_hash",
    "verify_and_upgrade",
]

__author__: str
__copyright__: str
__email__: str
__license__: str
__summary__: str
__title__: str
__uri__: str
__version__: str

def gensalt(rounds: int = 12, prefix: bytes = b"2b") -> bytes: ...
def hashpw(password: bytes, salt: bytes) -> bytes: ...
def checkpw(password: bytes, hashed_password: bytes) -> bool: ...
def kdf(
    password: bytes,
    salt: bytes,
    desired_key_bytes: int,
    rounds: int,
    ignore_few_rounds: bool = False,
) -> bytes: ...
