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

"""Tests for bcrypt cost evaluation and lazy (login-time) rotation."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

import bcrypt
from bcrypt.rotation import (
    MAX_ROUNDS,
    MIN_ROUNDS,
    CostEvaluation,
    CostPolicy,
    CostRotationManager,
    LoginResult,
    RotationStats,
    benchmark_cost,
    evaluate_cost,
    hash_cost,
    is_bcrypt_hash,
    needs_upgrade,
    recommend_rounds,
    rotate_if_needed,
    upgrade_hash,
)

PASSWORD = b"rotation-test-password"

#: Real upstream vectors covering every legacy prefix we must keep verifying.
LEGACY_VECTORS = [
    (
        b"U*U",
        b"$2a$05$CCCCCCCCCCCCCCCCCCCCC.E5YPO9kmyuRGyh0XouQYb4YMJKvyOeW",
        b"2a",
        5,
    ),
    (
        b"\xff\xff\xa3",
        b"$2y$05$/OK.fbVrR/bpIqNJ5ianF.CE5elHaaO4EbggVDjb8P19RukzXSM3e",
        b"2y",
        5,
    ),
    (
        b"Kk4DQuMMfZL9o",
        b"$2b$04$cVWp4XaNU8a4v1uMRum2SO026BWLIoQMD/TXg5uZV.0P.uO8m3YEm",
        b"2b",
        4,
    ),
]


def make_hash(
    cost: int, password: bytes = PASSWORD, prefix: bytes = b"2b"
) -> bytes:
    return bcrypt.hashpw(password, bcrypt.gensalt(cost, prefix=prefix))


@pytest.fixture(autouse=True)
def reset_global_rotation_state() -> Any:
    bcrypt.reset_rotation_stats()
    original_manager = bcrypt.get_rotation_manager()
    yield
    bcrypt.set_rotation_manager(original_manager)
    bcrypt.reset_rotation_stats()


class TestHashParsing:
    @pytest.mark.parametrize("cost", [4, 5, 7, 10, 12])
    def test_hash_cost_round_trip(self, cost: int) -> None:
        hashed = make_hash(cost)
        assert hash_cost(hashed) == cost
        assert bcrypt.cost_of_hash(hashed) == cost
        assert bcrypt.extract_cost(hashed) == cost

    @pytest.mark.parametrize(
        "hashed",
        [
            b"not-a-bcrypt-hash",
            b"$2z$12$" + b"A" * 53,
            b"$2b$03$" + b"A" * 53,
            b"$2b$32$" + b"A" * 53,
            b"$2b$12$short",
            b"$2b$12$",
            b"",
        ],
    )
    def test_hash_cost_invalid(self, hashed: bytes) -> None:
        with pytest.raises(ValueError):
            hash_cost(hashed)
        assert is_bcrypt_hash(hashed) is False

    def test_hash_cost_rejects_str(self) -> None:
        with pytest.raises(TypeError):
            hash_cost("$2b$04$" + "A" * 53)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "hashed",
        [
            make_hash(4),
            bcrypt.gensalt(12),
            b"$2a$05$CCCCCCCCCCCCCCCCCCCCC.E5YPO9kmyuRGyh0XouQYb4YMJKvyOeW",
        ],
    )
    def test_is_bcrypt_hash_true(self, hashed: bytes) -> None:
        assert is_bcrypt_hash(hashed) is True

    def test_is_bcrypt_hash_non_bytes(self) -> None:
        assert is_bcrypt_hash("nope") is False
        assert is_bcrypt_hash(None) is False


class TestAcceptanceThreeCostCombinations:
    """The acceptance criterion: three cost combinations upgrade at login."""

    @pytest.mark.parametrize(
        ("old_cost", "target_cost"),
        [(4, 8), (6, 10), (8, 12)],
        ids=["4->8", "6->10", "8->12"],
    )
    def test_manager_login_upgrades_to_target(
        self, old_cost: int, target_cost: int
    ) -> None:
        old_hash = make_hash(old_cost)
        manager = CostRotationManager(
            target_rounds=target_cost, stats=RotationStats()
        )

        result = manager.verify_login(PASSWORD, old_hash)

        assert isinstance(result, LoginResult)
        # Tuple unpacking contract.
        valid, new_hash, upgraded, old_rounds, new_rounds = result
        assert valid is True
        assert upgraded is True
        assert old_rounds == old_cost
        assert new_rounds == target_cost
        assert result.verified is True
        assert result.new_hash == new_hash == result.hash

        # The new hash carries exactly the target cost and verifies.
        assert hash_cost(new_hash) == target_cost
        assert bcrypt.checkpw(PASSWORD, new_hash) is True
        assert bcrypt.checkpw(b"a-wrong-password", new_hash) is False

        # The old hash remains fully verifiable after the upgrade.
        assert bcrypt.checkpw(PASSWORD, old_hash) is True
        assert hash_cost(old_hash) == old_cost

        snapshot = manager.stats.snapshot()
        assert snapshot["logins_checked"] == 1
        assert snapshot["logins_succeeded"] == 1
        assert snapshot["logins_failed"] == 0
        assert snapshot["upgrades_performed"] == 1
        assert snapshot["upgrades"] == 1
        assert snapshot["cost_distribution"] == {old_cost: 1}
        assert snapshot["upgrade_paths"] == {f"{old_cost}->{target_cost}": 1}

    @pytest.mark.parametrize(
        ("old_cost", "target_cost", "call"),
        [
            (4, 10, "positional"),
            (6, 12, "keyword"),
            (8, 12, "alias"),
        ],
    )
    def test_module_level_login_api(
        self, old_cost: int, target_cost: int, call: str
    ) -> None:
        old_hash = make_hash(old_cost)

        if call == "positional":
            result = bcrypt.checkpw_and_upgrade(
                PASSWORD, old_hash, target_cost
            )
        elif call == "keyword":
            result = bcrypt.login(PASSWORD, old_hash, target=target_cost)
        else:
            result = bcrypt.verify_and_upgrade(
                PASSWORD, old_hash, rounds=target_cost
            )

        assert result.valid and result.upgraded
        assert result.new_rounds == target_cost
        assert hash_cost(result.hash) == target_cost
        assert bcrypt.checkpw(PASSWORD, result.hash)
        assert bcrypt.checkpw(PASSWORD, old_hash)

        stats = bcrypt.rotation_stats_snapshot()
        assert stats["upgrades_performed"] == 1
        assert stats["upgrade_paths"][f"{old_cost}->{target_cost}"] == 1
        # The short-key alias report stays JSON serializable.
        json.dumps(stats)

    def test_app_persists_new_hash_and_old_keeps_working(self) -> None:
        stored = {"alice": make_hash(10)}
        old_hash = stored["alice"]

        result = bcrypt.checkpw_and_upgrade(PASSWORD, stored["alice"], 12)
        assert result.upgraded
        stored["alice"] = result.hash

        # The persisted (upgraded) hash authenticates the user.
        assert bcrypt.checkpw(PASSWORD, stored["alice"])
        assert hash_cost(stored["alice"]) == 12
        # The previous hash is still a valid bcrypt hash for the password
        # (e.g. for tokens issued before the rotation).
        assert bcrypt.checkpw(PASSWORD, old_hash)

        # A second login against the persisted hash is a no-op rotation.
        second = bcrypt.checkpw_and_upgrade(PASSWORD, stored["alice"], 12)
        assert second.valid is True
        assert second.upgraded is False
        assert second.hash == stored["alice"]
        assert bcrypt.rotation_stats_snapshot()["already_at_target"] == 1


class TestVerificationCompatibility:
    @pytest.mark.parametrize(
        ("password", "legacy_hash", "version", "cost"), LEGACY_VECTORS
    )
    def test_legacy_hashes_still_verify_and_can_rotate(
        self,
        password: bytes,
        legacy_hash: bytes,
        version: bytes,
        cost: int,
    ) -> None:
        # Existing verification contract is untouched.
        assert bcrypt.checkpw(password, legacy_hash) is True
        assert bcrypt.checkpw(b"definitely-wrong", legacy_hash) is False

        manager = CostRotationManager(target_rounds=cost + 3)
        result = manager.verify_login(password, legacy_hash)

        assert result.valid is True
        assert result.upgraded is True
        assert result.old_rounds == cost
        assert result.new_rounds == cost + 3
        assert bcrypt.checkpw(password, result.hash) is True
        assert bcrypt.checkpw(password, legacy_hash) is True

        # $2a$ keeps its prefix; legacy $2y$/$2x$ rotate onto $2b$.
        expected_prefix = version if version == b"2a" else b"2b"
        assert result.hash.startswith(
            b"$" + expected_prefix + b"$" + f"{cost + 3:02d}".encode() + b"$"
        )

    def test_checkpw_remains_bool_and_unchanged(self) -> None:
        hashed = make_hash(6)
        assert bcrypt.checkpw(PASSWORD, hashed) is True
        assert bcrypt.checkpw(PASSWORD + b"x", hashed) is False

    def test_str_inputs_still_raise_type_error(self) -> None:
        hashed = make_hash(4)
        with pytest.raises(TypeError):
            bcrypt.checkpw("password", hashed)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            bcrypt.checkpw(PASSWORD, hashed.decode())  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            bcrypt.checkpw_and_upgrade("password", hashed)  # type: ignore[arg-type]

    def test_malformed_hash_propagates_value_error(self) -> None:
        manager = CostRotationManager(target_rounds=10)
        with pytest.raises(ValueError):
            manager.verify_login(PASSWORD, b"$2b$12$incorrect")
        with pytest.raises(ValueError):
            needs_upgrade(b"garbage", 12)


class TestLoginOutcomes:
    def test_wrong_password_returns_failed_result_without_rehash(self) -> None:
        old_hash = make_hash(6)
        stats = RotationStats()
        manager = CostRotationManager(target_rounds=10, stats=stats)

        result = manager.verify_login(b"wrong-password", old_hash)

        assert result == LoginResult(
            valid=False,
            hash=old_hash,
            upgraded=False,
            old_rounds=6,
            new_rounds=6,
        )
        snapshot = stats.snapshot()
        assert snapshot["logins_checked"] == 1
        assert snapshot["logins_failed"] == 1
        assert snapshot["logins_succeeded"] == 0
        assert snapshot["upgrades_performed"] == 0

    def test_upgrade_hash_raises_on_wrong_password(self) -> None:
        old_hash = make_hash(6)
        with pytest.raises(ValueError, match="does not match"):
            upgrade_hash(b"wrong", old_hash, 10)
        with pytest.raises(ValueError, match="does not match"):
            rotate_if_needed(b"wrong", old_hash, 10)

    def test_rotate_if_needed_return_contract(self) -> None:
        old_hash = make_hash(5)
        new_hash = rotate_if_needed(PASSWORD, old_hash, 9)
        assert new_hash is not None
        assert hash_cost(new_hash) == 9
        assert bcrypt.checkpw(PASSWORD, new_hash)
        # Already at target -> None signals "nothing to persist".
        assert rotate_if_needed(PASSWORD, new_hash, 9) is None

    def test_already_at_target_is_not_upgraded(self) -> None:
        current = make_hash(10)
        manager = CostRotationManager(target_rounds=10, stats=RotationStats())
        result = manager.verify_login(PASSWORD, current)
        assert result.valid and result.upgraded is False
        assert result.hash == current
        assert manager.stats.snapshot()["already_at_target"] == 1

    def test_stronger_hash_is_never_downgraded(self) -> None:
        strong = make_hash(12)
        manager = CostRotationManager(target_rounds=8, stats=RotationStats())
        result = manager.verify_login(PASSWORD, strong)
        assert result.valid and result.upgraded is False
        assert result.hash == strong
        assert hash_cost(result.hash) == 12

    def test_needs_upgrade_variants(self) -> None:
        assert needs_upgrade(make_hash(4), 12) is True
        assert needs_upgrade(make_hash(12), 12) is False
        assert needs_upgrade(make_hash(13), 12) is False
        assert bcrypt.needs_rehash(make_hash(6), target=9) is True
        manager = CostRotationManager(target_rounds=7)
        assert manager.needs_upgrade(make_hash(6)) is True
        assert manager.needs_upgrade(make_hash(7)) is False

    def test_explicit_prefix_override(self) -> None:
        old_hash = make_hash(6, prefix=b"2b")
        manager = CostRotationManager(target_rounds=9)
        result = manager.verify_login(PASSWORD, old_hash, prefix=b"2a")
        assert result.upgraded
        assert result.hash.startswith(b"$2a$09$")
        assert bcrypt.checkpw(PASSWORD, result.hash)

    def test_invalid_target_rounds_rejected(self) -> None:
        manager = CostRotationManager(target_rounds=12)
        with pytest.raises(ValueError):
            manager.verify_login(PASSWORD, make_hash(4), target_rounds=3)
        with pytest.raises(ValueError):
            manager.verify_login(PASSWORD, make_hash(4), target_rounds=32)
        with pytest.raises(TypeError):
            manager.resolve_target_rounds("12")  # type: ignore[arg-type]


class TestStagedProgressiveRotation:
    def test_stepwise_upgrade_reaches_target(self) -> None:
        old_hash = make_hash(4)
        manager = CostRotationManager(
            target_rounds=8, upgrade_step=1, stats=RotationStats()
        )

        current = old_hash
        path: list[tuple[int, int, bool]] = []
        for _ in range(6):
            result = manager.verify_login(PASSWORD, current)
            path.append(
                (
                    result.old_rounds or -1,
                    result.new_rounds or -1,
                    result.upgraded,
                )
            )
            current = result.hash

        assert path == [
            (4, 5, True),
            (5, 6, True),
            (6, 7, True),
            (7, 8, True),
            (8, 8, False),
            (8, 8, False),
        ]
        # Every intermediate hash and the original remain valid.
        assert bcrypt.checkpw(PASSWORD, current)
        assert bcrypt.checkpw(PASSWORD, old_hash)
        snapshot = manager.stats.snapshot()
        assert snapshot["upgrades_performed"] == 4
        assert snapshot["upgrade_paths"] == {
            "4->5": 1,
            "5->6": 1,
            "6->7": 1,
            "7->8": 1,
        }

    def test_per_login_step_overrides_policy(self) -> None:
        old_hash = make_hash(4)
        manager = CostRotationManager(target_rounds=10)  # no policy step
        result = manager.verify_login(PASSWORD, old_hash, upgrade_step=2)
        assert result.new_rounds == 6
        assert result.upgraded is True


class TestCostEvaluation:
    @staticmethod
    def _exponential_benchmark(ms_at_round4: float = 1.0) -> Any:
        def fake_benchmark(
            rounds: int, *, repeats: int = 1, **kwargs: Any
        ) -> float:
            return ms_at_round4 * (2 ** (rounds - MIN_ROUNDS))

        return fake_benchmark

    def test_extrapolation_matches_exponential_scaling(self) -> None:
        evaluation = evaluate_cost(
            target_ms=16.0,
            reference_rounds=4,
            samples=1,
            benchmark_fn=self._exponential_benchmark(1.0),
            now=lambda: 1234.0,
        )
        assert isinstance(evaluation, CostEvaluation)
        assert evaluation.recommended_rounds == 8
        assert evaluation.reference_rounds == 4
        assert evaluation.reference_ms == 1.0
        assert evaluation.estimated_ms == pytest.approx(16.0)
        assert evaluation.evaluated_at == 1234.0

    @pytest.mark.parametrize(
        ("target_ms", "expected_rounds"),
        [
            (1.0, 4),
            (3.0, 6),
            (1024.0, 14),
            (10**9, MAX_ROUNDS),
            (0.001, MIN_ROUNDS),
        ],
    )
    def test_recommendation_clamps_and_rounds(
        self, target_ms: float, expected_rounds: int
    ) -> None:
        evaluation = evaluate_cost(
            target_ms=target_ms,
            reference_rounds=4,
            samples=1,
            benchmark_fn=self._exponential_benchmark(1.0),
        )
        assert evaluation.recommended_rounds == expected_rounds
        assert MIN_ROUNDS <= evaluation.recommended_rounds <= MAX_ROUNDS

    def test_recommend_rounds_helper(self) -> None:
        rounds = recommend_rounds(
            target_ms=32.0,
            reference_rounds=4,
            samples=1,
            benchmark_fn=self._exponential_benchmark(1.0),
        )
        assert rounds == 9

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"target_ms": 0},
            {"target_ms": -1.0},
            {"target_ms": "fast"},
            {"reference_rounds": 3},
            {"min_rounds": 20, "max_rounds": 10},
        ],
    )
    def test_evaluation_validation(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises((ValueError, TypeError)):
            evaluate_cost(benchmark_fn=self._exponential_benchmark(), **kwargs)

    def test_real_benchmark_smoke(self) -> None:
        measured = benchmark_cost(4, repeats=1)
        assert measured > 0
        evaluation = evaluate_cost(target_ms=50.0, samples=1)
        assert MIN_ROUNDS <= evaluation.recommended_rounds <= MAX_ROUNDS
        assert evaluation.reference_ms > 0

    def test_benchmark_validation(self) -> None:
        with pytest.raises(ValueError):
            benchmark_cost(3)
        with pytest.raises(ValueError):
            benchmark_cost(12, repeats=0)

    def test_auto_target_manager_evaluates_and_caches(self) -> None:
        monotonic = [0.0]
        wall = [1_700_000_000.0]
        stats = RotationStats()
        manager = CostRotationManager(
            target_rounds=None,
            target_duration_ms=16.0,
            evaluation_interval_seconds=100.0,
            stats=stats,
            benchmark_fn=self._exponential_benchmark(1.0),
            wall_clock=lambda: wall[0],
            perf_counter=lambda: monotonic[0],
        )

        old_hash = make_hash(4)
        result = manager.verify_login(PASSWORD, old_hash)
        assert result.upgraded is True
        assert result.new_rounds == 8
        assert stats.evaluations == 1
        assert stats.current_target_rounds == 8
        assert stats.last_evaluation_at == wall[0]

        # Cached evaluation is reused within the interval.
        manager.verify_login(PASSWORD, make_hash(4))
        assert stats.evaluations == 1

        # Advancing the monotonic clock past the interval triggers a
        # periodic re-assessment on the next login.
        monotonic[0] = 200.0
        manager.verify_login(PASSWORD, make_hash(4))
        assert stats.evaluations == 2

        # Explicit force re-evaluation always runs.
        manager.evaluate_cost(force=True)
        assert stats.evaluations == 3
        assert manager.maybe_evaluate() is not None


class TestStatistics:
    def test_snapshot_is_plain_data_and_json_serializable(self) -> None:
        stats = RotationStats()
        manager = CostRotationManager(target_rounds=8, stats=stats)
        manager.verify_login(PASSWORD, make_hash(4))
        manager.verify_login(b"bad", make_hash(4))
        manager.verify_login(PASSWORD, make_hash(8))

        snapshot = stats.snapshot()
        json.dumps(snapshot)

        assert snapshot["logins_checked"] == 3
        assert snapshot["logins_succeeded"] == 2
        assert snapshot["logins_failed"] == 1
        assert snapshot["upgrades_performed"] == 1
        assert snapshot["already_at_target"] == 1
        assert snapshot["cost_distribution"] == {4: 2, 8: 1}
        assert snapshot["upgrade_paths"] == {"4->8": 1}
        assert snapshot["total_upgrade_time_ms"] >= 0.0
        assert snapshot["avg_upgrade_time_ms"] >= 0.0
        assert snapshot["last_upgrade_at"] is not None

        # Attribute-style accessors on the stats object.
        assert stats.checks == 3
        assert stats.upgrades == 1
        assert stats.skipped == 1
        assert stats.failures == 1
        assert "RotationStats" in repr(stats)

    def test_reset_clears_counters(self) -> None:
        stats = RotationStats()
        stats.record_check(4)
        stats.record_upgrade(4, 8, 1.5, 0.0)
        stats.record_evaluation(12, 0.0)
        stats.reset()
        snapshot = stats.snapshot()
        assert snapshot["logins_checked"] == 0
        assert snapshot["upgrades_performed"] == 0
        assert snapshot["cost_distribution"] == {}
        assert snapshot["upgrade_paths"] == {}
        assert snapshot["last_upgrade_at"] is None
        assert snapshot["current_target_rounds"] is None

    def test_global_stats_and_manager_configuration(self) -> None:
        assert isinstance(bcrypt.get_rotation_stats(), RotationStats)
        manager = bcrypt.configure_rotation(target_rounds=9, upgrade_step=2)
        assert isinstance(manager, CostRotationManager)
        assert bcrypt.get_rotation_manager() is manager

        result = bcrypt.checkpw_and_upgrade(PASSWORD, make_hash(4))
        assert result.upgraded is True
        # Policy step applies through the configured default manager.
        assert result.new_rounds == 6

        assert isinstance(bcrypt.get_stats(), dict)
        with pytest.raises(TypeError):
            bcrypt.set_rotation_manager(object())  # type: ignore[arg-type]


class TestConcurrency:
    def test_concurrent_logins_share_stats_safely(self) -> None:
        stats = RotationStats()
        manager = CostRotationManager(target_rounds=6, stats=stats)
        hashes = [make_hash(4) for _ in range(32)]

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(lambda h: manager.verify_login(PASSWORD, h), hashes)
            )

        assert len(results) == 32
        assert all(result.valid and result.upgraded for result in results)
        assert all(result.new_rounds == 6 for result in results)
        for result, old_hash in zip(results, hashes):
            assert bcrypt.checkpw(PASSWORD, result.hash)
            assert bcrypt.checkpw(PASSWORD, old_hash)

        snapshot = stats.snapshot()
        assert snapshot["logins_checked"] == 32
        assert snapshot["upgrades_performed"] == 32
        assert snapshot["cost_distribution"] == {4: 32}
        assert snapshot["upgrade_paths"] == {"4->6": 32}


class TestPolicyValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"target_rounds": 3},
            {"target_rounds": 32},
            {"target_rounds": "12"},
            {"target_duration_ms": 0},
            {"target_duration_ms": -5},
            {"evaluation_interval_seconds": -1},
            {"upgrade_step": 0},
            {"upgrade_step": -1},
            {"upgrade_step": 1.5},
            {"prefix": b"2c"},
            {"min_rounds": 20, "max_rounds": 10},
        ],
    )
    def test_invalid_policy(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises((ValueError, TypeError)):
            CostPolicy(**kwargs)

    def test_policy_object_passed_to_manager(self) -> None:
        policy = CostPolicy(target_rounds=11, prefix=b"2b")
        manager = CostRotationManager(policy=policy, stats=RotationStats())
        assert manager.policy is policy
        result = manager.verify_login(PASSWORD, make_hash(5))
        assert result.new_rounds == 11
        assert result.hash.startswith(b"$2b$11$")


class TestPublicApiSurface:
    def test_all_public_names_exported(self) -> None:
        for name in bcrypt.__all__:
            assert hasattr(bcrypt, name), name

    @pytest.mark.parametrize(
        "name",
        [
            "checkpw_and_upgrade",
            "login",
            "verify_and_upgrade",
            "needs_upgrade",
            "needs_rehash",
            "upgrade_hash",
            "rotate_hash",
            "evaluate_cost",
            "recommend_rounds",
            "benchmark_cost",
            "hash_cost",
            "is_bcrypt_hash",
            "rotate_if_needed",
            "get_rotation_stats",
            "rotation_stats_snapshot",
            "get_stats",
            "reset_rotation_stats",
            "get_rotation_manager",
            "set_rotation_manager",
            "configure_rotation",
            "CostRotationManager",
            "RotationManager",
            "RotationStats",
            "LoginResult",
            "CostEvaluation",
            "CostPolicy",
        ],
    )
    def test_names_are_available(self, name: str) -> None:
        assert getattr(bcrypt, name) is not None

    def test_manager_aliases_point_to_login(self) -> None:
        manager = CostRotationManager(target_rounds=6)
        assert manager.login == manager.verify_login
        assert manager.checkpw_and_upgrade == manager.verify_login
        assert manager.verify_and_upgrade == manager.verify_login
        assert manager.authenticate == manager.verify_login


class TestManagerPrimitivesAndBranches:
    def test_login_result_alias_properties(self) -> None:
        result = CostRotationManager(target_rounds=8).verify_login(
            PASSWORD, make_hash(4)
        )
        assert result.valid is True
        assert result.verified is True
        assert result.ok is True
        assert result.upgraded is True
        assert result.rotated is True
        assert result.new_hash == result.hash
        assert result.updated_hash == result.hash
        assert result.upgraded_hash == result.hash

        current = CostRotationManager(target_rounds=4).verify_login(
            PASSWORD, make_hash(4)
        )
        assert current.rotated is False
        assert current.ok is True

    def test_bytearray_and_memoryview_hashes_accepted(self) -> None:
        hashed = make_hash(6)
        assert hash_cost(bytearray(hashed)) == 6
        assert hash_cost(memoryview(hashed)) == 6
        manager = CostRotationManager(target_rounds=9)
        result = manager.verify_login(PASSWORD, bytearray(hashed))
        assert result.upgraded is True
        assert bcrypt.checkpw(PASSWORD, result.hash)

    @pytest.mark.parametrize(
        "bad_cost", [b"$2b$xx$" + b"A" * 53, b"$2b$$" + b"A" * 53]
    )
    def test_non_numeric_cost_rejected(self, bad_cost: bytes) -> None:
        with pytest.raises(ValueError):
            hash_cost(bad_cost)

    def test_benchmark_argument_validation(self) -> None:
        with pytest.raises(TypeError):
            benchmark_cost("12")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            benchmark_cost(4, password="not-bytes")  # type: ignore[arg-type]

    def test_evaluate_cost_rejects_non_positive_benchmark(self) -> None:
        with pytest.raises(RuntimeError, match="non-positive"):
            evaluate_cost(
                target_ms=10.0,
                reference_rounds=4,
                samples=1,
                benchmark_fn=lambda rounds, repeats=1, **kwargs: 0.0,
            )

    def test_manager_upgrade_hash_success_and_noop(self) -> None:
        stats = RotationStats()
        manager = CostRotationManager(target_rounds=8, stats=stats)
        old_hash = make_hash(4)

        new_hash = manager.upgrade_hash(PASSWORD, old_hash)
        assert hash_cost(new_hash) == 8
        assert bcrypt.checkpw(PASSWORD, new_hash)
        assert bcrypt.checkpw(PASSWORD, old_hash)
        assert stats.upgrades == 1

        # Already at target: the original hash is returned unchanged and no
        # upgrade is recorded.
        same = manager.upgrade_hash(PASSWORD, new_hash)
        assert same == new_hash
        assert stats.upgrades == 1

    def test_manager_upgrade_hash_with_step(self) -> None:
        manager = CostRotationManager(
            target_rounds=10, upgrade_step=2, stats=RotationStats()
        )
        new_hash = manager.upgrade_hash(PASSWORD, make_hash(4))
        assert hash_cost(new_hash) == 6

    def test_rehash_uses_policy_target_and_validates(self) -> None:
        manager = CostRotationManager(target_rounds=7)
        old_hash = make_hash(4)

        # rounds=None resolves to the policy target.
        rehashed = manager.rehash(PASSWORD, old_hash)
        assert hash_cost(rehashed) == 7
        assert bcrypt.checkpw(PASSWORD, rehashed)

        with pytest.raises(TypeError):
            manager.rehash(PASSWORD, old_hash, rounds="8")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            manager.rehash(PASSWORD, old_hash, rounds=3)
        with pytest.raises(ValueError):
            manager.rehash(PASSWORD, old_hash, rounds=32)

    def test_rehash_error_is_counted_and_propagates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stats = RotationStats()
        manager = CostRotationManager(target_rounds=8, stats=stats)

        def boom(*args: Any, **kwargs: Any) -> bytes:
            raise RuntimeError("rehash failed")

        monkeypatch.setattr(manager, "rehash", boom)
        with pytest.raises(RuntimeError, match="rehash failed"):
            manager.verify_login(PASSWORD, make_hash(4))
        assert stats.snapshot()["rehash_errors"] == 1

    def test_manager_stats_accessors(self) -> None:
        manager = CostRotationManager(target_rounds=6)
        manager.verify_login(PASSWORD, make_hash(4))
        assert manager.stats_snapshot()["upgrades_performed"] == 1
        manager.reset_stats()
        assert manager.stats_snapshot()["logins_checked"] == 0

    def test_module_upgrade_hash_success(self) -> None:
        bcrypt.reset_rotation_stats()
        old_hash = make_hash(5)
        new_hash = bcrypt.upgrade_hash(PASSWORD, old_hash, 9)
        assert hash_cost(new_hash) == 9
        assert bcrypt.checkpw(PASSWORD, new_hash)
        assert bcrypt.checkpw(PASSWORD, old_hash)
        assert bcrypt.rotation_stats_snapshot()["upgrades_performed"] == 1
