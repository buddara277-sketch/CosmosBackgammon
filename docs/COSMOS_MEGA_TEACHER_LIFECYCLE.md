# Cosmos Mega Teacher — lifecycle design

Status: design only. This document does not enable training, tournaments, APK builds, or automatic model promotion.

## 1. Purpose

Build an isolated research laboratory that can repeatedly:
1. collect complete, provenance-rich game and position records;
2. obtain independent position/move evaluations from available teachers;
3. train candidate generations without overwriting existing weights;
4. compare candidates in controlled paired tournaments;
5. promote a candidate only when evidence supports a real improvement;
6. preserve reports, checkpoints, and reproducible experiment metadata.

The Android game remains the production consumer. The laboratory must never become a second source of game rules.

## 2. Non-negotiable boundaries

- `Rules.kt` remains the only authority for legal moves, complete-turn generation, maximal dice use, opening exceptions, and applying moves.
- No Python strategy may invent or apply a move. Strategies score candidates generated and validated by the Kotlin engine.
- No experiment writes into production model assets or shipped APK files.
- Every model checkpoint is immutable after publication and identified by model name, generation, parent checkpoint, source commit, dataset version, training configuration, and SHA-256.
- Alice64 is not modified by the laboratory. The first tournament must establish its actual strength and role before we decide whether to create an Alice successor training line. If that line is later approved, it starts from a copy of the original checkpoint; the original remains preserved.
- Bot5, Nova64, Orion128, Alice64 and future candidates keep separate identities. A change to one does not silently change another.
- Training and tournament workflows are manual/approval-gated initially. No schedule or automatic dispatch is enabled by this design.

## 3. Lifecycle state machine

`COLLECT → VALIDATE → LABEL → TRAIN → EVALUATE → TOURNAMENT → PROMOTE or REJECT → ARCHIVE`

Each transition produces a versioned artifact and machine-readable report.

### Collect
Capture complete games and selected positions with:
- unique game and position IDs;
- source (existing tournament, self-play, human game, or generated test);
- source commit and rules/engine version;
- player/model IDs and exact checkpoint hashes;
- dice sequence, side to move, board state, complete legal candidate paths;
- full move sequence, terminal result, and termination reason.

A tournament result is not automatically a high-quality label for every position in that game.

### Validate
Reject records with illegal/incomplete turns, invalid checker counts, missing provenance, duplicate IDs, inconsistent dice, or an engine/version mismatch. Revalidate legal paths through the production Kotlin rules.

Deduplicate exact positions while retaining all game/source references. Split train/validation/test by whole game IDs, never by individual positions, to prevent leakage.

### Label
Use the Strategy Council to collect independent opinions from available teachers (initially the real Kotlin ExpertSearch adapter; later strategies only after independent validation).

For each candidate, store teacher identity/version, search settings, score scale, diagnostics, and whether the teacher abstained. Do not average uncalibrated scores from different strategies.

Where practical, use deeper teacher re-analysis on selected positions. Record final game outcome as a separate, low-confidence signal; do not treat it as equivalent to a teacher evaluation. Conflicting teacher opinions are retained, not silently collapsed.

### Train
Train a candidate in a separate output directory from a pinned parent checkpoint and a pinned dataset version. Record random seeds, hyperparameters, code commit, runtime/device, metrics, and artifact hashes.

Use a held-out test set split by whole games. Do not select a model using its training metrics. Preserve the previous champion even if training fails or the candidate regresses.

The initial training plan may reuse and improve the existing value-network pipeline. A policy head or value/policy multi-head model is a later experiment, not an assumed requirement for the first safe cycle.

### Evaluate and tournament
Run offline checks first: finite outputs, legal-candidate coverage, calibration/MAE where labels support it, mirror/symmetry checks where valid, and inference compatibility.

Then use paired matches:
- identical pre-generated dice streams for both sides of a pair;
- swap colors/seats for the paired game;
- fixed, published seed list;
- enough games to estimate uncertainty;
- report win rate, draw rate if applicable, confidence intervals, and rating difference;
- compare against the current champion and fixed baselines, including Alice64 and Bot5 when present.

A single short win streak is not a promotion criterion. If the tournament is underpowered or inconclusive, retain the existing champion and gather more evidence only after approval.

### Promote or reject
Promotion is an explicit gated decision. A challenger must:
- pass all integrity and inference checks;
- beat the incumbent by a predeclared practical margin;
- have a confidence interval that supports the claimed improvement;
- avoid material regressions on held-out position suites and key game phases.

If evidence is inconclusive, keep both artifacts and do not promote. Promotion changes only the laboratory champion pointer; it does not automatically replace a production APK model.

## 4. Model registry and champion policy

Maintain an append-only registry with:
- model ID, family, generation, parent ID and immutable checkpoint hash;
- training dataset ID and label provenance;
- source commit and training configuration;
- evaluation and tournament report IDs;
- status: candidate, incumbent, rejected, archived, or baseline.

Keep separate family champions if useful (Nova, Orion, Alice successors), plus an overall laboratory champion. A family champion cannot overwrite another family or the immutable baseline.

Alice policy is intentionally undecided until the current five-contestant tournament report is available. The report should first tell us how Alice64 performs against Nova64, Orion128, Bot5 and the other contestant. Only then should we decide whether Alice is primarily a benchmark/teacher, an active family to evolve, or both. Any future Alice successor is a new artifact; Alice64 itself stays intact.

## 5. Continuous improvement, introduced gradually

Do not start with an always-on autonomous loop. Introduce stages:

1. **Foundation:** contracts, Strategy Council, real ExpertSearch bridge, validation and tests.
2. **Data layer:** versioned game/position schema, provenance, validation, deduplication and whole-game splits.
3. **Teacher layer:** independent strategy adapters, disagreement analysis, selective deeper re-analysis.
4. **Training layer:** reproducible candidate training and immutable checkpoints.
5. **Arena:** paired, seeded tournaments and statistical reports.
6. **Promotion gate:** champion/challenger decision with explicit approval.
7. **Automation:** only after several successful manual cycles; scheduled collection/training may be considered, but production promotion remains gated.

## 6. Operational safeguards

- No APK build, Android packaging, production deployment, or production model replacement in research workflows.
- No training or tournament run is started by a documentation or unit-test change.
- CI for the foundation may compile the isolated JVM bridge and run Python unit tests only.
- Long-running training/tournament workflows must have separate workflow names, permissions, concurrency groups, resource limits, cancellation behavior, and explicit inputs.
- Reports must clearly distinguish completed, failed, cancelled, and inconclusive runs.
- Never claim that a model improved based only on training loss or agreement with its teacher.

## 7. Immediate next implementation milestones

1. Add versioned dataset record contracts and schema tests.
2. Add a validator that checks provenance, board invariants, candidate completeness metadata, and whole-game split isolation. It must not duplicate game-rule logic.
3. Add a JSONL dataset writer/reader with deterministic serialization and content hashes.
4. Add a fake strategy and council tests for abstentions, disagreements, invalid IDs, and reproducibility.
5. Only after these pass, design the first real game-log adapter. It must be read-only and must not trigger training or tournaments.

Current scope: implementation and isolated validation only. No model training, no tournament execution, and no APK builds.
