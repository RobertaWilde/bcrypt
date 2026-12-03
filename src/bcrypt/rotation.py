# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cost-factor evaluation and lazy bcrypt cost rotation.

The bcrypt work factor (the ``$2b$<rounds>$`` parameter) should be raised
periodically as hardware gets faster.  This module provides the policy and
bookkeeping needed to do that without a disruptive bulk migration:

* :func:`evaluate_cost` benchmarks the current hardware and recommends a
  cost that keeps a single hash near a target latency.
* :meth:`CostRotationManager.verify_login` verifies a password exactly like
  :func:`bcrypt.checkpw` and, when the stored hash uses a cost below the
  configured target, transparently returns a freshly rehashed hash at the
  target cost.  The application persists that new hash; the old hash keeps
  verifying through :func:`bcrypt.checkpw` until it is replaced.
* :class:`RotationStats` records the rotation state (checks, upgrades,
  per-cost distribution and upgrade paths) and exposes a JSON-friendly
  snapshot.

The lower-level :func:`hash_cost`, :func:`needs_upgrade` and
:func:`upgrade_hash` helpers cover integrations that manage their own login
flow.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Union

from ._bcrypt import checkpw, gensalt, hashpw

__all__ = [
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
    "benchmark_cost",
    "checkpw_and_upgrade",
    "cost_of_hash",
    "evaluate_cost",
    "extract_cost",
    "get_rotation_manager",
    "get_rotation_stats",
    "get_stats",
    "hash_cost",
    "is_bcrypt_hash",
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

#: Smallest cost accepted by :func:`bcrypt.gensalt` and the bcrypt format.
MIN_ROUNDS = 4
#: Largest cost accepted by :func:`bcrypt.gensalt` and the bcrypt format.
MAX_ROUNDS = 31
#: The cost used by :func:`bcrypt.gensalt` when none is given; the default
#: target for rotations when no hardware-derived target is configured.
DEFAULT_ROUNDS = 12
#: Default target latency (milliseconds) for a single bcrypt computation
#: when the target cost is derived from a hardware benchmark.
DEFAULT_TARGET_DURATION_MS = 250.0
#: Default cadence (seconds) at which an auto-evaluating manager re-runs a
#: benchmark instead of reusing its cached recommendation.
DEFAULT_EVALUATION_INTERVAL_SECONDS = 24 * 60 * 60

_BCRYPT_VERSIONS = (b"2a", b"2b", b"2y", b"2x")

BytesLike = Union[bytes, bytearray, memoryview]
BenchmarkFn = Callable[..., float]


class CostEvaluation(NamedTuple):
    """Result of a hardware cost evaluation.

    .. versionadded:: 5.2.0

    Attributes:
        recommended_rounds: The cost expected to best match
            :attr:`target_ms` on this machine.
        reference_rounds: The cost that was actually benchmarked.
        reference_ms: Median measured milliseconds per hash at
            ``reference_rounds``.
        estimated_ms: Estimated milliseconds per hash at the recommended
            cost (bcrypt time doubles for every additional round).
        target_ms: The desired per-hash latency the evaluation aimed for.
        samples: Number of benchmark samples taken at the reference cost.
        evaluated_at: Wall-clock time (``time.time``) of the evaluation.
    """

    recommended_rounds: int
    reference_rounds: int
    reference_ms: float
    estimated_ms: float
    target_ms: float
    samples: int
    evaluated_at: float


class LoginResult(NamedTuple):
    """Outcome of a login verified through :class:`CostRotationManager`.

    .. versionadded:: 5.2.0

    The tuple form is ``(valid, hash, upgraded, old_rounds, new_rounds)``.
    ``hash`` is the value the application should persist: the freshly
    rehashed password when ``upgraded`` is true, otherwise the original
    stored hash.
    """

    valid: bool
    hash: bytes
    upgraded: bool = False
    old_rounds: int | None = None
    new_rounds: int | None = None

    @property
    def verified(self) -> bool:
        """Alias for :attr:`valid`."""
        return self.valid

    @property
    def ok(self) -> bool:
        """Alias for :attr:`valid`."""
        return self.valid

    @property
    def new_hash(self) -> bytes:
        """The hash to persist (new hash after an upgrade, else original)."""
        return self.hash

    @property
    def updated_hash(self) -> bytes:
        """Alias for :attr:`hash`."""
        return self.hash

    @property
    def upgraded_hash(self) -> bytes:
        """Alias for :attr:`hash`."""
        return self.hash

    @property
    def rotated(self) -> bool:
        """Alias for :attr:`upgraded`."""
        return self.upgraded


def _coerce_bytes(value: BytesLike, name: str) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, (bytearray, memoryview)):
        return bytes(value)
    raise TypeError(f"{name} must be bytes, not {type(value).__name__}")


def parse_hash(hashed_password: BytesLike) -> tuple[bytes, int]:
    """Parse a bcrypt hash into its version prefix and cost factor.

    Only the structural fields are inspected; the hash digest itself is not
    validated cryptographically.  Raises :class:`ValueError` for values that
    are not well-formed bcrypt hashes and :class:`TypeError` for non-byte
    input, matching :func:`bcrypt.checkpw`.

    .. versionadded:: 5.2.0
    """
    raw = _coerce_bytes(hashed_password, "hashed_password")
    parts = raw.split(b"$")
    # A bcrypt hash looks like ``$2b$12$<22 salt chars><31 hash chars>``.
    if len(parts) < 4 or parts[0] != b"":
        raise ValueError("Invalid bcrypt hash")
    version = parts[1]
    cost_raw = parts[2]
    remainder = parts[3]
    if version not in _BCRYPT_VERSIONS:
        raise ValueError("Invalid bcrypt version")
    try:
        cost = int(cost_raw)
    except ValueError:
        raise ValueError("Invalid bcrypt cost") from None
    if not MIN_ROUNDS <= cost <= MAX_ROUNDS:
        raise ValueError("Invalid bcrypt cost")
    if len(remainder) < 22:
        raise ValueError("Invalid bcrypt hash")
    return version, cost


def hash_cost(hashed_password: BytesLike) -> int:
    """Return the cost factor (number of rounds) encoded in a bcrypt hash.

    .. versionadded:: 5.2.0
    """
    return parse_hash(hashed_password)[1]


#: Descriptive alias for :func:`hash_cost`.
cost_of_hash = hash_cost
#: Descriptive alias for :func:`hash_cost`.
extract_cost = hash_cost


def is_bcrypt_hash(value: Any) -> bool:
    """Return ``True`` if *value* has the structural shape of a bcrypt hash.

    This never raises; it is intended for inventory/filtering code that
    scans mixed credential stores.

    .. versionadded:: 5.2.0
    """
    if not isinstance(value, (bytes, bytearray, memoryview)):
        return False
    try:
        parse_hash(value)
    except (ValueError, TypeError):
        return False
    return True


def benchmark_cost(
    rounds: int = DEFAULT_ROUNDS,
    *,
    repeats: int = 3,
    password: bytes = b"bcrypt-cost-benchmark",
    prefix: bytes = b"2b",
) -> float:
    """Measure the median time of a bcrypt hash at *rounds* in milliseconds.

    *repeats* hashes are computed with the same random salt and the median
    elapsed time is returned.  The benchmark releases the GIL while the
    native bcrypt computation runs.

    .. versionadded:: 5.2.0
    """
    if not isinstance(rounds, int) or isinstance(rounds, bool):
        raise TypeError("rounds must be an integer")
    if not MIN_ROUNDS <= rounds <= MAX_ROUNDS:
        raise ValueError("Invalid rounds")
    if not isinstance(repeats, int) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not isinstance(password, bytes):
        raise TypeError("password must be bytes")
    salt = gensalt(rounds, prefix=prefix)
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        hashpw(password, salt)
        samples.append((time.perf_counter() - started) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


def evaluate_cost(
    *,
    target_ms: float = DEFAULT_TARGET_DURATION_MS,
    reference_rounds: int = 10,
    samples: int = 3,
    min_rounds: int = MIN_ROUNDS,
    max_rounds: int = MAX_ROUNDS,
    benchmark_fn: BenchmarkFn = benchmark_cost,
    now: Callable[[], float] = time.time,
) -> CostEvaluation:
    """Recommend a bcrypt cost for this hardware.

    A single reference cost is benchmarked and the result is extrapolated
    using bcrypt's exponential scaling (one extra round roughly doubles the
    work).  Extrapolation keeps the evaluation cheap even when the target
    cost would itself be expensive to hash.

    .. versionadded:: 5.2.0

    :param target_ms: Desired wall-clock milliseconds per hash.
    :param reference_rounds: The cost to actually benchmark (kept in the
        cheap range by default).
    :param samples: Benchmark samples passed to *benchmark_fn*.
    :param min_rounds: Lower bound for the recommendation.
    :param max_rounds: Upper bound for the recommendation.
    :param benchmark_fn: Callable with the same signature as
        :func:`benchmark_cost`; injectable for tests.
    :param now: Wall-clock source for :attr:`CostEvaluation.evaluated_at`.
    """
    if isinstance(target_ms, bool) or not isinstance(target_ms, (int, float)):
        raise TypeError("target_ms must be a number")
    if target_ms <= 0:
        raise ValueError("target_ms must be positive")
    if not MIN_ROUNDS <= reference_rounds <= MAX_ROUNDS:
        raise ValueError("Invalid reference_rounds")
    if not MIN_ROUNDS <= min_rounds <= max_rounds <= MAX_ROUNDS:
        raise ValueError("Invalid round bounds")

    reference_ms = float(benchmark_fn(reference_rounds, repeats=samples))
    if reference_ms <= 0:
        raise RuntimeError("bcrypt benchmark returned a non-positive time")

    raw_recommendation = reference_rounds + math.log2(target_ms / reference_ms)
    recommended = math.floor(raw_recommendation + 0.5)
    recommended = max(min_rounds, min(max_rounds, recommended))
    estimated_ms = reference_ms * (2 ** (recommended - reference_rounds))

    return CostEvaluation(
        recommended_rounds=recommended,
        reference_rounds=reference_rounds,
        reference_ms=reference_ms,
        estimated_ms=estimated_ms,
        target_ms=float(target_ms),
        samples=samples,
        evaluated_at=float(now()),
    )


def recommend_rounds(
    *,
    target_ms: float = DEFAULT_TARGET_DURATION_MS,
    **kwargs: Any,
) -> int:
    """Return only the recommended cost from :func:`evaluate_cost`.

    .. versionadded:: 5.2.0
    """
    return evaluate_cost(target_ms=target_ms, **kwargs).recommended_rounds


@dataclass
class CostPolicy:
    """Configuration for lazy cost rotation.

    .. versionadded:: 5.2.0

    :param target_rounds: The cost to rotate hashes up to.  When ``None`` the
        target is derived periodically from ``target_duration_ms`` via
        :func:`evaluate_cost`.
    :param target_duration_ms: Target per-hash latency used when
        ``target_rounds`` is ``None``.
    :param evaluation_interval_seconds: How often an auto-evaluating target
        is re-measured (periodic reassessment of hardware).
    :param upgrade_step: When set, a single login raises the cost by at most
        this many rounds (staged/progressive rotation); ``None`` jumps
        directly to the target so one login reaches the target cost.
    :param prefix: Prefix for newly generated salts (``b"2b"`` or
        ``b"2a"``); ``None`` preserves the version prefix of the hash being
        upgraded.
    """

    target_rounds: int | None = DEFAULT_ROUNDS
    target_duration_ms: float = DEFAULT_TARGET_DURATION_MS
    evaluation_interval_seconds: float = DEFAULT_EVALUATION_INTERVAL_SECONDS
    upgrade_step: int | None = None
    prefix: bytes | None = None
    min_rounds: int = MIN_ROUNDS
    max_rounds: int = MAX_ROUNDS

    def __post_init__(self) -> None:
        if self.target_rounds is not None:
            if not isinstance(self.target_rounds, int) or isinstance(
                self.target_rounds, bool
            ):
                raise TypeError("target_rounds must be an integer or None")
            if not MIN_ROUNDS <= self.target_rounds <= MAX_ROUNDS:
                raise ValueError("Invalid target_rounds")
        if not isinstance(self.target_duration_ms, (int, float)) or (
            self.target_duration_ms <= 0
        ):
            raise ValueError("target_duration_ms must be positive")
        if (
            not isinstance(self.evaluation_interval_seconds, (int, float))
            or self.evaluation_interval_seconds < 0
        ):
            raise ValueError(
                "evaluation_interval_seconds must be non-negative"
            )
        if self.upgrade_step is not None and (
            not isinstance(self.upgrade_step, int)
            or isinstance(self.upgrade_step, bool)
            or self.upgrade_step < 1
        ):
            raise ValueError("upgrade_step must be a positive integer or None")
        if self.prefix is not None and self.prefix not in (b"2a", b"2b"):
            raise ValueError("prefix must be b'2a' or b'2b' or None")
        if not MIN_ROUNDS <= self.min_rounds <= self.max_rounds <= MAX_ROUNDS:
            raise ValueError("Invalid round bounds")


class RotationStats:
    """Thread-safe counters for a :class:`CostRotationManager`.

    Every login checked through the manager is counted, along with the
    resulting rotation outcome and the distribution of costs observed.
    Use :meth:`snapshot` for a plain, JSON-friendly report and
    :meth:`reset` to clear all counters.

    .. versionadded:: 5.2.0
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.logins_checked = 0
        self.logins_succeeded = 0
        self.logins_failed = 0
        self.upgrades_performed = 0
        self.already_at_target = 0
        self.rehash_errors = 0
        self.evaluations = 0
        self.cost_distribution: dict[int, int] = {}
        self.upgrade_paths: dict[tuple[int, int], int] = {}
        self.total_upgrade_time_ms = 0.0
        self.last_upgrade_at: float | None = None
        self.last_evaluation_at: float | None = None
        self.current_target_rounds: int | None = None

    @property
    def checks(self) -> int:
        """Number of login hashes inspected."""
        return self.logins_checked

    @property
    def upgrades(self) -> int:
        """Number of hashes rehashed at a higher cost."""
        return self.upgrades_performed

    @property
    def skipped(self) -> int:
        """Number of successful logins whose hash already met the target."""
        return self.already_at_target

    @property
    def failures(self) -> int:
        """Number of logins where the password did not match."""
        return self.logins_failed

    def record_check(self, cost: int) -> None:
        with self._lock:
            self.logins_checked += 1
            self.cost_distribution[cost] = (
                self.cost_distribution.get(cost, 0) + 1
            )

    def record_login_succeeded(self) -> None:
        with self._lock:
            self.logins_succeeded += 1

    def record_login_failed(self) -> None:
        with self._lock:
            self.logins_failed += 1

    def record_already_current(self, cost: int) -> None:
        with self._lock:
            self.already_at_target += 1

    def record_upgrade(
        self, old_cost: int, new_cost: int, elapsed_ms: float, at: float
    ) -> None:
        with self._lock:
            self.upgrades_performed += 1
            path = (old_cost, new_cost)
            self.upgrade_paths[path] = self.upgrade_paths.get(path, 0) + 1
            self.total_upgrade_time_ms += elapsed_ms
            self.last_upgrade_at = at

    def record_rehash_error(self) -> None:
        with self._lock:
            self.rehash_errors += 1

    def record_evaluation(self, recommended_rounds: int, at: float) -> None:
        with self._lock:
            self.evaluations += 1
            self.last_evaluation_at = at
            self.current_target_rounds = recommended_rounds

    def snapshot(self) -> dict[str, Any]:
        """Return a plain-data copy of the rotation statistics.

        ``cost_distribution`` maps observed cost factors to counts;
        ``upgrade_paths`` maps ``"old->new"`` strings to counts so the
        result is JSON serializable.
        """
        with self._lock:
            return {
                "logins_checked": self.logins_checked,
                "checks": self.logins_checked,
                "logins_succeeded": self.logins_succeeded,
                "successful_logins": self.logins_succeeded,
                "logins_failed": self.logins_failed,
                "failures": self.logins_failed,
                "upgrades_performed": self.upgrades_performed,
                "upgrades": self.upgrades_performed,
                "already_at_target": self.already_at_target,
                "skipped": self.already_at_target,
                "rehash_errors": self.rehash_errors,
                "evaluations": self.evaluations,
                "cost_distribution": dict(self.cost_distribution),
                "upgrade_paths": {
                    f"{old}->{new}": count
                    for (old, new), count in self.upgrade_paths.items()
                },
                "total_upgrade_time_ms": self.total_upgrade_time_ms,
                "avg_upgrade_time_ms": (
                    self.total_upgrade_time_ms / self.upgrades_performed
                    if self.upgrades_performed
                    else 0.0
                ),
                "last_upgrade_at": self.last_upgrade_at,
                "last_evaluation_at": self.last_evaluation_at,
                "current_target_rounds": self.current_target_rounds,
            }

    def reset(self) -> None:
        """Clear all counters and histograms."""
        with self._lock:
            self.logins_checked = 0
            self.logins_succeeded = 0
            self.logins_failed = 0
            self.upgrades_performed = 0
            self.already_at_target = 0
            self.rehash_errors = 0
            self.evaluations = 0
            self.cost_distribution.clear()
            self.upgrade_paths.clear()
            self.total_upgrade_time_ms = 0.0
            self.last_upgrade_at = None
            self.last_evaluation_at = None
            self.current_target_rounds = None

    def __repr__(self) -> str:
        snap = self.snapshot()
        return (
            "RotationStats("
            f"checked={snap['logins_checked']}, "
            f"upgrades={snap['upgrades_performed']}, "
            f"failed={snap['logins_failed']})"
        )


class CostRotationManager:
    """Verify logins and lazily rotate bcrypt hashes to the target cost.

    A manager bundles a :class:`CostPolicy` with a :class:`RotationStats`
    instance.  Applications typically keep one shared manager (and one
    shared stats object) and call :meth:`verify_login` from their login
    path, persisting ``LoginResult.hash`` whenever ``LoginResult.upgraded``
    is true.

    .. versionadded:: 5.2.0
    """

    def __init__(
        self,
        target_rounds: int | None = DEFAULT_ROUNDS,
        *,
        target_duration_ms: float = DEFAULT_TARGET_DURATION_MS,
        evaluation_interval_seconds: float = (
            DEFAULT_EVALUATION_INTERVAL_SECONDS
        ),
        upgrade_step: int | None = None,
        prefix: bytes | None = None,
        policy: CostPolicy | None = None,
        stats: RotationStats | None = None,
        benchmark_fn: BenchmarkFn = benchmark_cost,
        wall_clock: Callable[[], float] = time.time,
        perf_counter: Callable[[], float] = time.perf_counter,
    ) -> None:
        if policy is not None:
            self.policy = policy
        else:
            self.policy = CostPolicy(
                target_rounds=target_rounds,
                target_duration_ms=target_duration_ms,
                evaluation_interval_seconds=evaluation_interval_seconds,
                upgrade_step=upgrade_step,
                prefix=prefix,
            )
        self.stats = stats if stats is not None else RotationStats()
        self._benchmark_fn = benchmark_fn
        self._wall_clock = wall_clock
        self._perf_counter = perf_counter
        self._lock = threading.RLock()
        self._evaluation: CostEvaluation | None = None
        self._last_evaluation_mono = 0.0

    def evaluate_cost(self, force: bool = True) -> CostEvaluation:
        """Run (or reuse the cached) hardware cost evaluation.

        When the policy has an explicit ``target_rounds`` the evaluation is
        still measured for reporting, but the resolved target remains the
        configured one.  In auto mode (``target_rounds=None``) the
        recommendation becomes the effective target and is recorded in
        :attr:`stats`.
        """
        with self._lock:
            now_mono = self._perf_counter()
            fresh = (
                force
                or self._evaluation is None
                or (
                    now_mono - self._last_evaluation_mono
                    >= self.policy.evaluation_interval_seconds
                )
            )
            if fresh:
                evaluation = evaluate_cost(
                    target_ms=self.policy.target_duration_ms,
                    min_rounds=self.policy.min_rounds,
                    max_rounds=self.policy.max_rounds,
                    benchmark_fn=self._benchmark_fn,
                    now=self._wall_clock,
                )
                self._evaluation = evaluation
                self._last_evaluation_mono = now_mono
                target = (
                    self.policy.target_rounds
                    if self.policy.target_rounds is not None
                    else evaluation.recommended_rounds
                )
                self.stats.record_evaluation(target, self._wall_clock())
            assert self._evaluation is not None
            return self._evaluation

    def maybe_evaluate(self) -> CostEvaluation:
        """Return the current evaluation, re-measuring when due.

        The first call always runs a benchmark; later calls reuse the cached
        :class:`CostEvaluation` until ``evaluation_interval_seconds`` has
        elapsed.  This is the hook for a periodic background assessment.
        """
        return self.evaluate_cost(force=False)

    def resolve_target_rounds(
        self, override: int | None = None, *, force_evaluate: bool = False
    ) -> int:
        """Return the cost upgrades should target.

        An explicit *override* (per-login target) wins; otherwise the
        policy's fixed target is used, or a cached/fresh evaluation when the
        policy is in hardware-derived mode.
        """
        if override is not None:
            if not isinstance(override, int) or isinstance(override, bool):
                raise TypeError("target_rounds must be an integer")
            if not MIN_ROUNDS <= override <= MAX_ROUNDS:
                raise ValueError("Invalid target_rounds")
            return override
        if self.policy.target_rounds is not None:
            return self.policy.target_rounds
        evaluation = self.evaluate_cost(force=force_evaluate)
        return evaluation.recommended_rounds

    def needs_upgrade(
        self, hashed_password: BytesLike, target_rounds: int | None = None
    ) -> bool:
        """Return ``True`` when *hashed_password* uses a cost below target."""
        _, cost = parse_hash(hashed_password)
        target = self.resolve_target_rounds(target_rounds)
        return cost < target

    def _upgrade_cost(self, old_cost: int, target: int) -> int:
        if old_cost >= target:
            return old_cost
        step = self.policy.upgrade_step
        if step is None:
            return target
        return min(target, old_cost + step)

    def rehash(
        self,
        password: bytes,
        hashed_password: BytesLike,
        rounds: int | None = None,
        *,
        prefix: bytes | None = None,
    ) -> bytes:
        """Rehash *password* with a fresh salt at *rounds*.

        This is the low-level rotation primitive: it does not verify the
        password (the caller is expected to have authenticated first).
        When *prefix* is ``None`` the version prefix of
        *hashed_password* is preserved, keeping ``$2a$``/``$2b$``/``$2y$``
        hashes on their original format.
        """
        version, _ = parse_hash(hashed_password)
        if rounds is None:
            rounds = self.resolve_target_rounds()
        if not isinstance(rounds, int) or isinstance(rounds, bool):
            raise TypeError("rounds must be an integer")
        if not MIN_ROUNDS <= rounds <= MAX_ROUNDS:
            raise ValueError("Invalid rounds")
        if prefix is None:
            prefix = (
                self.policy.prefix
                if self.policy.prefix is not None
                else version
            )
            # gensalt only generates $2a$/$2b$ salts; legacy $2y$/$2x$
            # hashes are verified as-is but rotated onto the modern $2b$
            # format (functionally identical to $2y$).
            if prefix not in (b"2a", b"2b"):
                prefix = b"2b"
        salt = gensalt(rounds, prefix=prefix)
        return hashpw(password, salt)

    def upgrade_hash(
        self,
        password: bytes,
        hashed_password: BytesLike,
        target_rounds: int | None = None,
        *,
        prefix: bytes | None = None,
    ) -> bytes:
        """Verify *password* and return a rehashed hash at the target cost.

        Raises :class:`ValueError` when the password does not match the
        existing hash.  If the hash already meets or exceeds the target,
        the original hash is returned unchanged.
        """
        _, old_cost = parse_hash(hashed_password)
        if not checkpw(password, hashed_password):
            raise ValueError(
                "password does not match the existing bcrypt hash"
            )
        target = self.resolve_target_rounds(target_rounds)
        new_cost = self._upgrade_cost(old_cost, target)
        if new_cost <= old_cost:
            return _coerce_bytes(hashed_password, "hashed_password")
        started = self._perf_counter()
        new_hash = self.rehash(
            password, hashed_password, new_cost, prefix=prefix
        )
        elapsed_ms = (self._perf_counter() - started) * 1000.0
        self.stats.record_upgrade(
            old_cost, new_cost, elapsed_ms, self._wall_clock()
        )
        return new_hash

    def verify_login(
        self,
        password: bytes,
        hashed_password: BytesLike,
        target_rounds: int | None = None,
        *,
        prefix: bytes | None = None,
        upgrade_step: int | None = None,
    ) -> LoginResult:
        """Authenticate a login and rotate the hash when its cost is low.

        The password is verified with the existing constant-time
        :func:`bcrypt.checkpw`, so every legacy hash (``$2a$``, ``$2b$``,
        ``$2y$`` and costs 4-31) keeps working.  On a successful login with
        a cost below the resolved target, a new hash at the upgraded cost
        is produced and returned in :class:`LoginResult`; the caller must
        persist ``result.hash``.  Statistics are updated for every call.
        """
        original = _coerce_bytes(hashed_password, "hashed_password")
        _, old_cost = parse_hash(original)
        self.stats.record_check(old_cost)

        if not checkpw(password, original):
            self.stats.record_login_failed()
            return LoginResult(
                valid=False,
                hash=original,
                upgraded=False,
                old_rounds=old_cost,
                new_rounds=old_cost,
            )

        self.stats.record_login_succeeded()
        target = self.resolve_target_rounds(target_rounds)
        step: int | None
        if upgrade_step is not None:
            step = upgrade_step
        else:
            step = self.policy.upgrade_step
        if step is not None:
            new_cost = min(target, old_cost + step)
        else:
            new_cost = target

        if new_cost <= old_cost:
            self.stats.record_already_current(old_cost)
            return LoginResult(
                valid=True,
                hash=original,
                upgraded=False,
                old_rounds=old_cost,
                new_rounds=old_cost,
            )

        started = self._perf_counter()
        try:
            new_hash = self.rehash(password, original, new_cost, prefix=prefix)
        except Exception:
            self.stats.record_rehash_error()
            raise
        elapsed_ms = (self._perf_counter() - started) * 1000.0
        self.stats.record_upgrade(
            old_cost, new_cost, elapsed_ms, self._wall_clock()
        )
        return LoginResult(
            valid=True,
            hash=new_hash,
            upgraded=True,
            old_rounds=old_cost,
            new_rounds=new_cost,
        )

    # Short, discoverable aliases for the login entry point.
    login = verify_login
    checkpw_and_upgrade = verify_login
    verify_and_upgrade = verify_login
    authenticate = verify_login

    def stats_snapshot(self) -> dict[str, Any]:
        """Return :meth:`RotationStats.snapshot` for this manager's stats."""
        return self.stats.snapshot()

    def reset_stats(self) -> None:
        """Reset this manager's rotation statistics."""
        self.stats.reset()


#: Process-wide default manager used by the module-level convenience
#: functions.  Applications with custom policy/stats should construct their
#: own :class:`CostRotationManager` and call its methods directly.
_default_manager = CostRotationManager()
_default_manager_lock = threading.RLock()


def get_rotation_manager() -> CostRotationManager:
    """Return the process-wide default :class:`CostRotationManager`."""
    return _default_manager


def set_rotation_manager(manager: CostRotationManager) -> None:
    """Replace the process-wide default manager used by module functions."""
    global _default_manager
    if not isinstance(manager, CostRotationManager):
        raise TypeError("manager must be a CostRotationManager")
    with _default_manager_lock:
        _default_manager = manager


def get_rotation_stats() -> RotationStats:
    """Return the stats object of the process-wide default manager."""
    return _default_manager.stats


def rotation_stats_snapshot() -> dict[str, Any]:
    """Return a JSON-friendly snapshot of the default rotation stats."""
    return _default_manager.stats.snapshot()


#: Concise alias for :func:`rotation_stats_snapshot`.
rotation_stats = rotation_stats_snapshot
#: Short alias returning the default manager's statistics snapshot.
get_stats = rotation_stats_snapshot


def reset_rotation_stats() -> None:
    """Reset the process-wide default rotation statistics."""
    _default_manager.stats.reset()


def configure_rotation(
    target_rounds: int | None = DEFAULT_ROUNDS,
    *,
    policy: CostPolicy | None = None,
    stats: RotationStats | None = None,
    **kwargs: Any,
) -> CostRotationManager:
    """Configure and install the process-wide default rotation manager.

    Extra keyword arguments are forwarded to :class:`CostRotationManager`
    (for example ``target_duration_ms`` or ``upgrade_step``).  The configured
    manager is returned and becomes the one used by the module-level
    convenience functions.

    .. versionadded:: 5.2.0
    """
    manager = CostRotationManager(
        target_rounds, policy=policy, stats=stats, **kwargs
    )
    set_rotation_manager(manager)
    return manager


def _resolve_target_alias(
    target_rounds: int | None,
    target: int | None,
    rounds: int | None,
    cost: int | None,
) -> int | None:
    for value in (target_rounds, target, rounds, cost):
        if value is not None:
            return value
    return None


def needs_upgrade(
    hashed_password: BytesLike,
    target_rounds: int | None = None,
    *,
    target: int | None = None,
    rounds: int | None = None,
    cost: int | None = None,
) -> bool:
    """Return whether *hashed_password* should be rotated to target cost.

    The target may be supplied as ``target_rounds`` or via the
    ``target``/``rounds``/``cost`` keyword aliases.  When omitted the default
    manager's policy target (cost 12) is used.
    """
    resolved = _resolve_target_alias(target_rounds, target, rounds, cost)
    return _default_manager.needs_upgrade(hashed_password, resolved)


def upgrade_hash(
    password: bytes,
    hashed_password: BytesLike,
    target_rounds: int | None = None,
    *,
    target: int | None = None,
    rounds: int | None = None,
    cost: int | None = None,
    prefix: bytes | None = None,
) -> bytes:
    """Verify *password* and return the hash rehashed at the target cost.

    Module-level convenience wrapper around
    :meth:`CostRotationManager.upgrade_hash` using the default manager.
    """
    resolved = _resolve_target_alias(target_rounds, target, rounds, cost)
    return _default_manager.upgrade_hash(
        password, hashed_password, resolved, prefix=prefix
    )


def checkpw_and_upgrade(
    password: bytes,
    hashed_password: BytesLike,
    target_rounds: int | None = None,
    *,
    target: int | None = None,
    rounds: int | None = None,
    cost: int | None = None,
    prefix: bytes | None = None,
    upgrade_step: int | None = None,
) -> LoginResult:
    """Verify a login and upgrade the hash cost on success.

    This is the main integration entry point: it behaves like
    :func:`bcrypt.checkpw` for authentication and additionally returns a
    :class:`LoginResult` whose ``hash`` is the upgraded hash when the stored
    cost is below the target.  Persist ``result.hash`` on ``upgraded``.

    The target cost may be passed positionally as ``target_rounds`` or via
    the ``target``/``rounds``/``cost`` keyword aliases.  Statistics are
    recorded in the process-wide :class:`RotationStats`; use a
    :class:`CostRotationManager` directly for isolated stats/policy.
    """
    resolved = _resolve_target_alias(target_rounds, target, rounds, cost)
    return _default_manager.verify_login(
        password,
        hashed_password,
        resolved,
        prefix=prefix,
        upgrade_step=upgrade_step,
    )


#: Aliases matching common naming conventions for the login entry point.
login = checkpw_and_upgrade
verify_and_upgrade = checkpw_and_upgrade


def rotate_if_needed(
    password: bytes,
    hashed_password: BytesLike,
    target_rounds: int | None = None,
    *,
    prefix: bytes | None = None,
) -> bytes | None:
    """Login-style rotation returning the new hash or ``None``.

    Returns the upgraded hash when authentication succeeds and a rotation
    happened, ``None`` when the hash was already at/above target, and
    raises :class:`ValueError` when the password is wrong.  Useful for
    callers that want a simple ``new_hash = rotate_if_needed(...)``
    integration.
    """
    result = checkpw_and_upgrade(
        password, hashed_password, target_rounds, prefix=prefix
    )
    if not result.valid:
        raise ValueError("password does not match the existing bcrypt hash")
    return result.hash if result.upgraded else None


#: Common alternative name for :func:`needs_upgrade`.
needs_rehash = needs_upgrade


#: Common alternative name for :func:`upgrade_hash`.
rotate_hash = upgrade_hash


#: Short alias for :func:`upgrade_hash`.
upgrade = upgrade_hash


#: Descriptive alias for :class:`CostRotationManager`.
RotationManager = CostRotationManager
