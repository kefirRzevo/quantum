#!/usr/bin/env python3

"""
Elitzur-Vaidman Bomb Tester — with optional Leggett-Garg correlation measurement

Modes:
  bomb (default):  Run the Zeno-improved bomb detection experiment.
  correlation:     Measure Leggett-Garg inequality parameter K(Δ) to test macrorealism.

The Leggett-Garg inequality K = C(t1,t2) + C(t2,t3) - C(t1,t3) ≤ 1 must hold
under macrorealism. Quantum mechanics violates it, reaching K = 3/2.
"""

import abc
import argparse
import random
from enum import Enum
from typing import Callable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt


def validate_filename(filename: str, fileext: str) -> str:
    """Validate output filename and ensure it has the given extension."""
    if not filename:
        raise RuntimeError("Output filename cannot be empty")
    if not fileext:
        raise RuntimeError("Output file extension cannot be empty")
    if filename.lower().endswith(f".{fileext}"):
        return filename
    return f"{filename}.{fileext}"


# ---- Types ----

Vector = npt.NDArray[np.floating]
Matrix = npt.NDArray[np.floating]
Probabilities = List[float]


# ---- Enums ----


class BombStatus(Enum):
    """Whether a package contains a bomb."""

    BOMB = True
    NO_BOMB = False


class TrialOutcome(Enum):
    """Possible results returned by a Trial."""

    DETECTED = "detected"
    NO_BOMB = "no_bomb"
    EXPLODED = "exploded"


class DisplayOutcome(Enum):
    """Display categories for visualization (Driver maps trial results here)."""

    BOMB_EXPLODED = (0, "Bomb\nExploded", "red")
    BOMB_DETECTED = (1, "Bomb\nDetected (+)", "green")
    BOMB_MISSED = (2, "Bomb\nMissed", "orange")
    NO_BOMB_FALSE = (3, "No Bomb\nFalse Alarm", "orange")
    NO_BOMB_CORRECT = (4, "No Bomb\nCorrect (+)", "green")

    def __init__(self, index: int, label: str, color: str) -> None:
        self.index = index
        self.label = label
        self.color = color


# ---- Constants ----

THETA_DEG: float = 2.0
THETA_RAD: float = np.radians(THETA_DEG)
NUM_STEPS: int = int(np.radians(90) / THETA_RAD)  # N = 45
NUM_TRIALS: int = 100
BOMB_PROBABILITY: float = 0.5
RANDOM_SEED: int = 42
MAX_DELTA: int = 90  # max step separation to scan

# Basis vectors
KET_0: Vector = np.array([1.0, 0.0])
KET_1: Vector = np.array([0.0, 1.0])


# ---- Core math helpers ----


def measurement_projectors(v: Vector, w: Vector) -> Tuple[Matrix, Matrix]:
    """Create projection operators for given vectors (1-qubit case)."""
    P_v: Matrix = np.outer(v, v.conj())
    P_w: Matrix = np.outer(w, w.conj())
    return P_v, P_w


def probs_normalized(
    state: Vector,
    projectors: Sequence[Matrix],
) -> Probabilities:
    """Calculate normalized measurement probabilities."""
    probs: List[float] = [float(np.abs(state.conj() @ P @ state)) for P in projectors]
    total_prob: float = sum(probs)
    return [p / total_prob for p in probs]


def measure_in_basis(state: Vector, v: Vector, w: Vector) -> Tuple[int, Vector]:
    """
    Measure 1-qubit state in {v, w} basis.
    Returns (outcome_index, collapsed_state).
    outcome 0 → projected onto v, outcome 1 → projected onto w.
    """
    P_v, P_w = measurement_projectors(v, w)
    prob_v, prob_w = probs_normalized(state, [P_v, P_w])

    if np.random.random() < prob_v:
        return 0, (P_v @ state) / np.sqrt(prob_v)
    return 1, (P_w @ state) / np.sqrt(prob_w)


# ---- Package ----


class Package(abc.ABC):
    """A package that may or may not contain a bomb (b -> 0 or b -> 1)."""

    @property
    @abc.abstractmethod
    def status(self) -> BombStatus: ...

    @abc.abstractmethod
    def measure(self, state: Vector) -> Tuple[int, Vector]: ...


class Bomb(Package):
    """A package containing a live bomb."""

    @property
    def status(self) -> BombStatus:
        return BombStatus.BOMB

    def measure(self, state: Vector) -> Tuple[int, Vector]:
        """Quantum measurement in {|0⟩, |1⟩}: b -> 0 survived, b -> 1 exploded."""
        return measure_in_basis(state, KET_0, KET_1)


class Dud(Package):
    """A package with no bomb — photon passes through."""

    @property
    def status(self) -> BombStatus:
        return BombStatus.NO_BOMB

    def measure(self, state: Vector) -> Tuple[int, Vector]:
        """No interaction — photon passes through unchanged."""
        return 0, state


# ---- Bomb Trial ----


class Trial:
    """
    Runs one trial of the Zeno-improved Elitzur-Vaidman bomb test.

    Forms the quantum state, queries the package at each step.
    Returns one of: detected, no_bomb, exploded.
    """

    def __init__(self, package: Package, epsilon: float, num_steps: int) -> None:
        self._package = package
        self._epsilon = epsilon
        self._num_steps = num_steps

    def run(self) -> TrialOutcome:
        state: Vector = KET_0.copy()

        c: float = np.cos(self._epsilon)
        s: float = np.sin(self._epsilon)
        R: Matrix = np.array([[c, -s], [s, c]])

        for _ in range(self._num_steps):
            state = R @ state
            outcome, state = self._package.measure(state)
            if outcome == 1:
                return TrialOutcome.EXPLODED

        outcome, _ = measure_in_basis(state, KET_0, KET_1)
        if outcome == 0:
            return TrialOutcome.DETECTED
        return TrialOutcome.NO_BOMB


# ---- Bomb Driver ----


def classify_result(trial_outcome: TrialOutcome, status: BombStatus) -> DisplayOutcome:
    """Map (trial outcome, actual bomb status) to a display category."""
    if trial_outcome == TrialOutcome.EXPLODED:
        return DisplayOutcome.BOMB_EXPLODED
    if status == BombStatus.BOMB:
        if trial_outcome == TrialOutcome.DETECTED:
            return DisplayOutcome.BOMB_DETECTED
        return DisplayOutcome.BOMB_MISSED
    else:
        if trial_outcome == TrialOutcome.NO_BOMB:
            return DisplayOutcome.NO_BOMB_CORRECT
        return DisplayOutcome.NO_BOMB_FALSE


def run_experiment(
    epsilon: float = THETA_RAD,
    num_steps: int = NUM_STEPS,
    num_trials: int = NUM_TRIALS,
    bomb_probability: float = BOMB_PROBABILITY,
    random_seed: int = RANDOM_SEED,
) -> List[int]:
    """Run the full Elitzur-Vaidman experiment and return counts for each display outcome."""
    np.random.seed(random_seed)
    random.seed(random_seed)

    results: List[int] = [0] * len(DisplayOutcome)

    for _ in range(num_trials):
        package: Package = Bomb() if np.random.random() < bomb_probability else Dud()
        trial = Trial(package, epsilon, num_steps)
        trial_outcome = trial.run()
        display = classify_result(trial_outcome, package.status)
        results[display.index] += 1

    return results


def main_bomb(output_file: str) -> None:
    results: List[int] = run_experiment()

    print(
        f"Elitzur-Vaidman Bomb Test  (ε = {THETA_DEG}°, N = {NUM_STEPS}, seed = {RANDOM_SEED})"
    )
    for o in DisplayOutcome:
        print(f"  {o.label.replace(chr(10), ' ')}: {results[o.index]}")

    total: int = sum(results)
    good: int = (
        results[DisplayOutcome.BOMB_DETECTED.index]
        + results[DisplayOutcome.NO_BOMB_CORRECT.index]
    )
    print(f"  Good outcomes (+): {good}/{total} ({100 * good / total:.1f}%)")

    labels: List[str] = [o.label for o in DisplayOutcome]
    colors: List[str] = [o.color for o in DisplayOutcome]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, results, color=colors, edgecolor="black")
    for bar, count in zip(bars, results):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(results) * 0.01,
            str(count),
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    plt.title(
        f"Elitzur-Vaidman Bomb Test (Zeno improved)\n"
        f"ε = {THETA_DEG}°, N = {NUM_STEPS} steps, "
        f"{NUM_TRIALS} trials, {BOMB_PROBABILITY * 100:.0f}% bomb prob"
    )
    plt.ylabel("Count")
    plt.xlabel("Outcome")
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()

    print(f"Results saved to {output_file}")


# ---- Leggett-Garg Correlation ----

PackageFactory = Callable[[], Package]


class CorrelationTrial:
    """
    Measures the two-time correlation Q(t_i) * Q(t_j) for a rotating qubit.

    The qubit starts in |0⟩ and rotates by ε per step. At steps t_i and t_j
    the package measures the qubit: outcome |0⟩ → Q=+1, outcome |1⟩ → Q=-1.
    """

    def __init__(
        self,
        package: Package,
        epsilon: float,
        t_i: int,
        t_j: int,
    ) -> None:
        self._package = package
        self._epsilon = epsilon
        self._t_i = t_i
        self._t_j = t_j

    def run(self) -> int:
        """Run one trial. Returns Q(t_i) * Q(t_j) ∈ {-1, +1}."""
        state: Vector = KET_0.copy()

        c: float = np.cos(self._epsilon)
        s: float = np.sin(self._epsilon)
        rotation: Matrix = np.array([[c, -s], [s, c]])

        q_i: int = 0

        for step in range(self._t_j + 1):
            if step > 0:
                state = rotation @ state

            if step == self._t_i:
                outcome, state = self._package.measure(state)
                q_i = 1 if outcome == 0 else -1

            elif step == self._t_j:
                outcome, state = self._package.measure(state)
                q_j = 1 if outcome == 0 else -1
                return q_i * q_j

        return 0  # unreachable


def compute_correlation(
    package_factory: PackageFactory,
    epsilon: float,
    t_i: int,
    t_j: int,
    num_trials: int,
) -> float:
    """Estimate C(t_i, t_j) = ⟨Q(t_i)Q(t_j)⟩ over many trials."""
    total: int = 0
    for _ in range(num_trials):
        trial = CorrelationTrial(package_factory(), epsilon, t_i, t_j)
        total += trial.run()
    return total / num_trials


def compute_leggett_garg_k(
    package_factory: PackageFactory,
    epsilon: float,
    delta: int,
    num_trials: int,
) -> float:
    """Compute K(Δ) = C(0,Δ) + C(Δ,2Δ) - C(0,2Δ) from simulation."""
    c_12 = compute_correlation(package_factory, epsilon, 0, delta, num_trials)
    c_23 = compute_correlation(package_factory, epsilon, delta, 2 * delta, num_trials)
    c_13 = compute_correlation(package_factory, epsilon, 0, 2 * delta, num_trials)
    return c_12 + c_23 - c_13


def main_correlation(output_file: str) -> None:
    np.random.seed(RANDOM_SEED)

    deltas = list(range(1, MAX_DELTA + 1))
    k_bomb: List[float] = []

    for delta in deltas:
        k_bomb.append(compute_leggett_garg_k(Bomb, THETA_RAD, delta, NUM_TRIALS))
        # k_dud.append(compute_leggett_garg_k(Dud, THETA_RAD, delta, NUM_TRIALS))

    print(f"Leggett-Garg Inequality Test (ε = {THETA_DEG}°, {NUM_TRIALS} trials/point)")
    print("  Macrorealist bound: K ≤ 1")

    plt.figure(figsize=(10, 6))
    plt.plot(deltas, k_bomb, "r.", markersize=3, alpha=0.7, label="Simulation (Bomb)")
    plt.axhline(y=1.0, color="black", linestyle="--", linewidth=1.5, label="Macrorealist bound (K ≤ 1)")

    plt.xlabel("Δ (step separation)")
    plt.ylabel("K = C(0,Δ) + C(Δ,2Δ) − C(0,2Δ)")
    plt.title(
        f"Leggett-Garg Inequality Violation\n"
        f"ε = {THETA_DEG}°, {NUM_TRIALS} trials per correlation, seed = {RANDOM_SEED}"
    )
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()

    print(f"Results saved to {output_file}")


# ---- CLI ----

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Elitzur-Vaidman Bomb Test with optional Leggett-Garg correlation measurement."
    )
    parser.add_argument(
        "--mode",
        "-m",
        nargs="?",
        default="correlation",
        choices=["bomb", "correlation"],
        help="Experiment mode: 'bomb' (default) or 'correlation' (Leggett-Garg)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output image path (default: qbomb.png / qbomb_correlation.png)",
    )
    args = parser.parse_args()

    if args.mode == "correlation":
        default_output = "qbomb_correlation.png"
        output_file: str = validate_filename(args.output or default_output, "png")
        main_correlation(output_file)
    else:
        default_output = "qbomb.png"
        output_file = validate_filename(args.output or default_output, "png")
        main_bomb(output_file)
