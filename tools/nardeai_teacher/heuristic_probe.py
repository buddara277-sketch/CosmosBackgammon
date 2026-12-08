#!/usr/bin/env python3
"""Probe Bot/ExpertSearch heuristic scores against NardeAI gen2 teacher_equity.

Reads the original 194-feature labelled CSV directly. No Kotlin exporter is
required. All counters are decoded into each side's own canonical frame:
head=23, movement toward 0, home=0..5. The opponent is rotated by +12.
"""
from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

N_FEATURES = 194
PHASES = ("opening", "middle", "endgame")
BOT_W = {
    "pip": 1.05, "off": 36.0, "made": 6.2, "longest_prime_sq": 1.9,
    "pressure": 0.55, "anchors": 3.4, "occupied": 0.45,
    "home_checkers": 1.35, "home_occ": 1.8, "home_made": 3.2,
    "head": 1.8, "gap": 0.8, "gap_all_home": 2.0,
    "excess_home": 1.25, "excess_all": 0.7,
    "off_bonus": 9.0, "off_bonus_home_pts": 1.1,
}
EXPERT_W = {
    "pip": 1.08, "pip_all_home": 0.82, "off": 38.0, "made": 7.0,
    "occupied": 0.7, "prime_each_sq": 1.25, "longest_prime_sq": 1.7,
    "trapped": 0.22, "anchors": 4.0, "home_checkers": 1.8,
    "home_points": 2.6, "off_bonus": 13.0, "off_bonus_home_pts": 2.0,
    "home_first_two": 1.4, "home_over_three": 1.1, "gap": 0.65,
    "gap_all_home": 2.6, "isolated": 0.35, "excess": 0.9, "head": 2.0,
}


def decode_count(features: np.ndarray, offset: int) -> int:
    overflow = float(features[offset + 3])
    if overflow > 1e-6:
        return int(round(3.0 + 2.0 * overflow))
    if features[offset + 2] >= 0.5:
        return 3
    if features[offset + 1] >= 0.5:
        return 2
    if features[offset] >= 0.5:
        return 1
    return 0


def rotate_opponent_to_own_frame(counts: np.ndarray) -> np.ndarray:
    """Map source slot p to the opponent's own-frame slot q=(p+12)%24."""
    return np.roll(counts, 12)


def decode_features(features: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    if features.shape != (N_FEATURES,):
        raise ValueError(f"expected {N_FEATURES} features, got {features.shape}")
    own = np.zeros(24, dtype=np.int64)
    opponent_source_frame = np.zeros(24, dtype=np.int64)
    for p in range(24):
        own[p] = decode_count(features, p * 8)
        opponent_source_frame[p] = decode_count(features, p * 8 + 4)
    opp = rotate_opponent_to_own_frame(opponent_source_frame)
    off_own = int(round(float(features[192]) * 15.0))
    off_opp = int(round(float(features[193]) * 15.0))
    for arr, off, label in ((own, off_own, "own"), (opp, off_opp, "opponent")):
        if np.any(arr < 0) or int(arr.sum()) + off != 15:
            raise ValueError(f"{label} checker conservation failed: board={arr.sum()}, off={off}")
    # own and opp are deliberately in separate side-relative frames.
    # Their indices may overlap; they are not a shared physical board array.
    return own, opp, off_own, off_opp


def pip_difference_from_raw_features(features: np.ndarray) -> int:
    """Match analyze_student_models.position_coverage() exactly."""
    own_pips = 0
    opponent_pips = 0
    for point in range(24):
        base = point * 8
        own_pips += (point + 1) * decode_count(features, base)
        opponent_pips += (((point + 12) % 24) + 1) * decode_count(features, base + 4)
    return own_pips - opponent_pips


def prime_run_lengths(made: np.ndarray) -> list[int]:
    runs: list[int] = []
    current = 0
    for value in made:
        if value:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return runs


def side_raw(counts: np.ndarray, opponent_own_frame: np.ndarray, off: int) -> dict:
    """Exact source-derived counters for one side in its own canonical frame."""
    made = counts >= 2
    occupied = counts >= 1
    runs = prime_run_lengths(made)
    longest = max(runs, default=0)
    prime_sq_sum = float(sum(n * n for n in runs if n >= 2))

    # In the opponent's own frame, the point opposite own slot p is q=(p+12)%24.
    # Source condition is opponent.progress(enemy) < opponent.progress(point),
    # which is q_enemy > q_point in this canonical representation.
    behind_made = 0
    for p in np.flatnonzero(made):
        q_point = (int(p) + 12) % 24
        behind_made += int(opponent_own_frame[q_point + 1:].sum())

    home = counts[:6]
    home_checkers = int(home.sum())
    occupied_home_indices = np.flatnonzero(home > 0)
    gaps = 0
    if occupied_home_indices.size:
        furthest_home_slot = int(occupied_home_indices.min())
        gaps = int(np.count_nonzero(home[furthest_home_slot:] == 0))

    # progress = 23 - canonical_slot. Source anchor ranges are progress 6..11
    # (Bot) and 6..14 (Expert), hence canonical slots 12..17 and 9..17.
    return {
        "pip": float(np.dot(np.arange(1, 25, dtype=float), counts)),
        "off": float(off),
        "made": int(made.sum()),
        "occupied": int(occupied.sum()),
        "made_home": int(made[:6].sum()),
        "occ_home": int(occupied[:6].sum()),
        "home_checkers": home_checkers,
        "longest_prime": int(longest),
        "prime_sq_sum": prime_sq_sum,
        "pressure": float(behind_made),
        "trapped": float(behind_made),
        "anchors_bot": int(made[12:18].sum()),
        "anchors_expert": int(made[9:18].sum()),
        "head": float(counts[23]),
        "gaps": gaps,
        "excess_all": float(np.maximum(counts - 2, 0).sum()),
        "excess_home": float(np.maximum(home - 3, 0).sum()),
        "home_first_two": float(np.minimum(home, 2).sum()),
        "home_over_three": float(np.maximum(home - 3, 0).sum()),
        "isolated": int((counts == 1).sum()),
        "all_home": home_checkers + off == 15,
    }


def bot_score(r: dict) -> float:
    w = BOT_W
    score = (
        -w["pip"] * r["pip"] + w["off"] * r["off"]
        + w["made"] * r["made"] + w["longest_prime_sq"] * r["longest_prime"] ** 2
        + w["pressure"] * r["pressure"] + w["anchors"] * r["anchors_bot"]
        + w["occupied"] * r["occupied"] + w["home_checkers"] * r["home_checkers"]
        + w["home_occ"] * r["occ_home"] + w["home_made"] * r["made_home"]
        - w["head"] * r["head"]
        - (w["gap_all_home"] if r["all_home"] else w["gap"]) * r["gaps"]
        - w["excess_home"] * r["excess_home"] - w["excess_all"] * r["excess_all"]
    )
    if r["all_home"]:
        score += w["off_bonus"] * r["off"] + w["off_bonus_home_pts"] * r["occ_home"]
    return float(score)


def expert_pip_weight(r: dict) -> float:
    return EXPERT_W["pip_all_home"] if r["all_home"] else EXPERT_W["pip"]


def expert_score(r: dict) -> float:
    w = EXPERT_W
    pip_weight = expert_pip_weight(r)
    score = (
        -pip_weight * r["pip"] + w["off"] * r["off"] + w["made"] * r["made"]
        + w["occupied"] * r["occupied"]
        + w["prime_each_sq"] * r["prime_sq_sum"]
        + w["longest_prime_sq"] * r["longest_prime"] ** 2
        + w["anchors"] * r["anchors_expert"] + w["trapped"] * r["trapped"]
        + w["home_checkers"] * r["home_checkers"]
        + w["home_points"] * r["made_home"]
        - (w["gap_all_home"] if r["all_home"] else w["gap"]) * r["gaps"]
        - w["isolated"] * r["isolated"] - w["excess"] * r["excess_all"]
        - w["head"] * r["head"]
        + w["home_first_two"] * r["home_first_two"]
        - w["home_over_three"] * r["home_over_three"]
    )
    if r["all_home"]:
        score += w["off_bonus"] * r["off"] + w["off_bonus_home_pts"] * r["made_home"]
    return float(score)


def evaluate_row(row: dict, formula: str) -> tuple[float, dict]:
    scorer = bot_score if formula == "bot" else expert_score
    own = side_raw(row["own"], row["opp"], row["off_own"])
    opp = side_raw(row["opp"], rotate_opponent_to_own_frame(row["own"]), row["off_opp"])
    total = scorer(own) - scorer(opp)
    components = {f"d_{key}": own[key] - opp[key]
                  for key in own if key != "all_home"}
    return total, components


def phase_name(value: str) -> str:
    value = value.strip().lower().replace("_", "-")
    if value in ("endgame-labelled", "endgame", "late"):
        return "endgame"
    return value


def load_dataset(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"phase", "teacher_equity", *(f"feature_{i}" for i in range(N_FEATURES))}
        missing = sorted(required - set(reader.fieldnames or []))
        if missing:
            raise SystemExit(f"Input CSV is missing columns: {missing[:12]}")
        for index, raw in enumerate(reader):
            try:
                features = np.asarray([float(raw[f"feature_{i}"]) for i in range(N_FEATURES)],
                                      dtype=np.float64)
                if not np.isfinite(features).all():
                    raise ValueError("non-finite feature value")
                own, opp, off_own, off_opp = decode_features(features)
                equity = float(raw["teacher_equity"])
                if not np.isfinite(equity) or not -1.00001 <= equity <= 1.00001:
                    raise ValueError(f"teacher_equity outside [-1,1]: {equity}")
            except (TypeError, ValueError) as exc:
                raise SystemExit(f"Invalid dataset row {index}: {exc}") from exc
            phase = phase_name(raw["phase"])
            if phase not in PHASES:
                raise SystemExit(f"Unknown phase in dataset row {index}: {raw['phase']!r}")
            rows.append({
                "game_id": raw.get("game_id", ""),
                "row_index": index,
                "phase": phase,
                "teacher_equity": equity,
                "own": own, "opp": opp, "off_own": off_own, "off_opp": off_opp,
            })
    if not rows:
        raise SystemExit("Input CSV contains no data rows")
    return rows


def ols(y: np.ndarray, x: np.ndarray):
    design = np.column_stack([x, np.ones(len(y))])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ coef
    residual = float(np.sum((y - pred) ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    return coef, (1.0 - residual / total if total > 0 else float("nan"))


def self_test() -> None:
    f = np.zeros(N_FEATURES, dtype=np.float64)
    f[23 * 8] = f[23 * 8 + 1] = f[23 * 8 + 2] = 1.0
    f[23 * 8 + 3] = 6.0
    f[11 * 8 + 4] = f[11 * 8 + 5] = f[11 * 8 + 6] = 1.0
    f[11 * 8 + 7] = 6.0
    own, opp, off_own, off_opp = decode_features(f)
    assert own[23] == 15 and int(own.sum()) == 15
    assert opp[23] == 15 and int(opp.sum()) == 15
    assert off_own == off_opp == 0
    assert np.dot(np.arange(1, 25), own) == 360
    assert np.dot(np.arange(1, 25), opp) == 360
    assert pip_difference_from_raw_features(f) == 0
    assert rotate_opponent_to_own_frame(np.eye(1, 24, 11, dtype=np.int64).ravel())[23] == 1

    empty = np.zeros(24, dtype=np.int64)

    # P1: opponent source slots 21 and 13 become own-frame 9 and 1.
    own1 = empty.copy(); own1[15] = 2
    opp1 = empty.copy(); opp1[9] = 2; opp1[1] = 2
    p1 = side_raw(own1, opp1, 11)
    assert p1["pressure"] == 2

    # P2: own slot 3 maps to opponent slot 15; q=9 is not behind.
    own2 = empty.copy(); own2[3] = 2
    opp2 = empty.copy(); opp2[9] = 15
    p2 = side_raw(own2, opp2, 0)
    assert p2["pressure"] == 0

    # Made-only anchor counts, with occupied singleton control.
    a1 = empty.copy(); a1[9] = 2; a1[12] = 1
    ar1 = side_raw(a1, empty, 12)
    assert (ar1["anchors_bot"], ar1["anchors_expert"]) == (0, 1)
    a2 = empty.copy(); a2[12] = 2
    ar2 = side_raw(a2, empty, 13)
    assert (ar2["anchors_bot"], ar2["anchors_expert"]) == (1, 1)

    # PR1: 15-17 is length 3. Slot 13 is separated by empty slot 14;
    # adding it does not turn the run into length 4.
    pr1 = empty.copy(); pr1[[15, 16, 17]] = 2
    pr1a = side_raw(pr1, empty, 9)
    assert pr1a["longest_prime"] == 3
    assert abs(1.9 * 9 - 17.1) < 1e-9
    assert abs(1.25 * 9 + 1.7 * 9 - 26.55) < 1e-9
    pr1[13] = 2
    pr1b = side_raw(pr1, empty, 7)
    assert pr1b["longest_prime"] == 3
    assert pr1b["prime_sq_sum"] == 9

    # PR2: two separate length-2 runs.
    pr2 = empty.copy(); pr2[[15, 16, 21, 22]] = 2
    pr2r = side_raw(pr2, empty, 7)
    assert pr2r["longest_prime"] == 2 and pr2r["prime_sq_sum"] == 8
    assert abs(1.9 * 4 - 7.6) < 1e-9
    assert abs(1.25 * 8 + 1.7 * 4 - 16.8) < 1e-9

    # H1: home slots 3 and 5, 11 borne off; one gap at slot 4.
    h1 = empty.copy(); h1[3] = 2; h1[5] = 2
    h1r = side_raw(h1, empty, 11)
    assert h1r["all_home"] and h1r["gaps"] == 1

    # AH: 14 checkers home + one at slot 11; 11->5 changes all_home.
    ah0 = np.asarray([3, 3, 3, 2, 2, 1] + [0] * 18, dtype=np.int64)
    ah0[11] = 1
    ah1 = ah0.copy(); ah1[11] -= 1; ah1[5] += 1
    assert int(ah0[:6].sum()) == 14 and int(ah0.sum()) == 15
    assert int(ah1[:6].sum()) == 15 and int(ah1.sum()) == 15
    ahb = side_raw(ah0, empty, 0); aha = side_raw(ah1, empty, 0)
    assert not ahb["all_home"] and aha["all_home"]
    assert expert_pip_weight(ahb) == 1.08 and expert_pip_weight(aha) == 0.82

    # F3: move a made pair 19->14; opponent source slot 12 rotates to q=0.
    f3b = empty.copy(); f3b[19] = 2; f3b[23] = 13
    f3opp = empty.copy(); f3opp[0] = 15
    f3a = f3b.copy(); f3a[19] -= 2; f3a[14] += 2
    rb = side_raw(f3b, f3opp, 0); ra = side_raw(f3a, f3opp, 0)
    assert rb["pressure"] == ra["pressure"] == 0
    assert ra["anchors_bot"] - rb["anchors_bot"] == 1
    assert ra["made"] == rb["made"] and ra["occupied"] == rb["occupied"]
    assert abs((bot_score(ra) - bot_score(rb)) - 13.9) < 1e-9

    # Initial-position pip and full-score deltas are checked separately.
    before = side_raw(own, opp, 0)
    moved = own.copy(); moved[23] -= 1; moved[12] += 1
    after = side_raw(moved, opp, 0)
    pip_gain = -BOT_W["pip"] * (after["pip"] - before["pip"])
    full_gain = bot_score(after) - bot_score(before)
    assert abs(pip_gain - 11.55) < 1e-9
    assert abs(full_gain - 14.50) < 1e-9

    print(json.dumps({
        "self_test": "passed",
        "frame": "own head 23; opponent source head 11 -> own-frame 23",
        "pips_each": 360,
        "pressure": {"P1": p1["pressure"], "P2": p2["pressure"]},
        "anchors": {"A1": [ar1["anchors_bot"], ar1["anchors_expert"]],
                    "A2": [ar2["anchors_bot"], ar2["anchors_expert"]]},
        "prime": {"PR1_longest_with_slot13": pr1b["longest_prime"],
                  "PR2_longest": pr2r["longest_prime"],
                  "PR2_sum_squares": pr2r["prime_sq_sum"]},
        "home": {"H1_gaps": h1r["gaps"],
                 "AH_all_home": [ahb["all_home"], aha["all_home"]],
                 "AH_expert_pip_weights": [expert_pip_weight(ahb), expert_pip_weight(aha)]},
        "F3_bot_delta": bot_score(ra) - bot_score(rb),
        "pip_component_gain": pip_gain, "full_bot_score_gain": full_gain
    }, indent=2))
    
    
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="original labelled CSV with feature_0..feature_193")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--kotlin-scores", type=Path, default=None,
                        help="optional CSV: game_id,row_index,bot_score,expert_score")
    parser.add_argument("--self-test", action="store_true",
                        help="run synthetic frame/decode/score invariants; reads no dataset")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.input is None or args.output_dir is None:
        parser.error("--input and --output-dir are required unless --self-test is used")

    rows = load_dataset(args.input.resolve())
    scores: dict[str, np.ndarray] = {}
    component_rows: dict[str, list[dict]] = {}
    for formula in ("bot", "expert"):
        totals, comps = [], []
        for row in rows:
            score, component = evaluate_row(row, formula)
            totals.append(score)
            comps.append(component)
        scores[formula] = np.asarray(totals, dtype=np.float64)
        component_rows[formula] = comps

    y = np.asarray([row["teacher_equity"] for row in rows], dtype=np.float64)
    phases = np.asarray([row["phase"] for row in rows])
    comp_names = list(component_rows["bot"][0])
    result_records, fitted_records = [], []
    for phase in PHASES + ("all",):
        selected = np.ones(len(y), dtype=bool) if phase == "all" else phases == phase
        if int(selected.sum()) < 3:
            continue
        target = y[selected]
        for formula in ("bot", "expert"):
            raw_score = scores[formula][selected]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pr = pearsonr(raw_score, target)
                sr = spearmanr(raw_score, target)
            (slope, intercept), r2 = ols(target, raw_score.reshape(-1, 1))
            result_records.append({
                "formula": formula, "phase": phase, "n": int(selected.sum()),
                "pearson_r": float(pr.statistic), "pearson_p": float(pr.pvalue),
                "spearman_rho": float(sr.statistic), "spearman_p": float(sr.pvalue),
                "ols_slope": float(slope), "ols_intercept": float(intercept),
                "ols_r2": float(r2),
            })
            x = np.asarray([[component_rows[formula][j][k] for k in comp_names]
                            for j in np.flatnonzero(selected)], dtype=np.float64)
            coef, component_r2 = ols(target, x)
            for name, value in zip(comp_names, coef[:-1]):
                fitted_records.append({"formula": formula, "phase": phase,
                                       "component": name, "coef": float(value)})
            fitted_records.append({"formula": formula, "phase": phase,
                                    "component": "ols_r2", "coef": float(component_r2)})

    kotlin_check = None
    if args.kotlin_scores:
        lookup = {}
        with args.kotlin_scores.resolve().open("r", encoding="utf-8-sig", newline="") as fh:
            for item in csv.DictReader(fh):
                lookup[(item["game_id"], int(item["row_index"]))] = (
                    float(item["bot_score"]), float(item["expert_score"]))
        diffs = {"bot": [], "expert": []}
        for index, row in enumerate(rows):
            key = (row["game_id"], row["row_index"])
            if key in lookup:
                diffs["bot"].append(abs(lookup[key][0] - scores["bot"][index]))
                diffs["expert"].append(abs(lookup[key][1] - scores["expert"][index]))
        kotlin_check = {name: {
            "n_matched": len(values),
            "max_abs_diff": float(max(values)) if values else None,
            "n_over_0_5": int(sum(value > 0.5 for value in values)),
        } for name, values in diffs.items()}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "heuristic_probe_results.csv"
    components_path = args.output_dir / "heuristic_probe_components.csv"
    summary_path = args.output_dir / "heuristic_probe_summary.json"

    def write_csv(path: Path, records: list[dict]) -> None:
        if not records:
            raise SystemExit(f"No records to write: {path}")
        with path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(
                key for record in records for key in record)))
            writer.writeheader()
            writer.writerows(records)

    write_csv(results_path, result_records)
    write_csv(components_path, fitted_records)
    summary = {
        "schema_version": 2,
        "input_csv": str(args.input.resolve()),
        "n_rows": len(rows),
        "coordinate_frame": {
            "own_head_slot": 23, "own_home_slots": [0, 5],
            "opponent_source_head_slot": 11,
            "opponent_rotation": "q=(p+12)%24",
            "opponent_own_frame_head_slot": 23,
            "auto_flip": False,
        },
        "kotlin_cross_check": kotlin_check,
        "weights": {"bot": BOT_W, "expert": EXPERT_W},
        "outputs": {"results_csv": results_path.name,
                    "components_csv": components_path.name},
    }
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"n_rows": len(rows), "outputs": [
        str(results_path), str(components_path), str(summary_path)]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
