# NardeAI external teacher audit

Date checked: 2026-12-06
Upstream: https://github.com/ruslan-shikh/NardeAI
Upstream ref inspected: main
Cosmos branch: experimental/nardeai-128-training

## Decision

NardeAI is the strongest candidate found so far for an external Long Narde reference engine. Its repository contains a complete Long Narde engine, several search/neural agents, committed checkpoints, training notes, and a published round-robin rating table.

**Do not copy, redistribute, embed, or train from its checkpoint files yet.** The upstream repository tree inspected on 2026-12-06 contains no LICENSE file and no explicit model license/terms. Availability of a public checkpoint is not permission to reuse it. Ask the author for explicit permission and terms before obtaining or using weights in CosmosBackgammon.

## What is actually published

- `checkpoints/best.pt`: tracked binary checkpoint, 466,737 bytes.
- `checkpoints/gen/xfmr.pt`: tracked checkpoint; training ledger describes it as a 64-dimensional transformer, 3 layers, and the strongest single net in the author's reported experiments.
- `checkpoints/gen/gen2.pt`: MLP generation, hidden=256, layers=2.
- Training ledger reports the transformer at 0.534 +/- 0.019 duplicate-dice win rate versus gen2, and the router at 0.528 +/- 0.020. These are upstream-reported results, not independently reproduced.
- `benchmarks/ratings.json` reports a round-robin with 120 games per pair, updated 2026-06-07. It ranks gen3 (gen2 at 3-ply) first, transformer second, and router third. This is a useful lead, not independent proof of strength.
- The upstream engine uses exact probabilities for all 21 unordered dice outcomes and full-turn legal move generation. Neural inference is combined with expectiminimax; the documented deployed configuration is 2-ply.

## Compatibility findings

### Board orientation: compatible by deterministic conversion

NardeAI stores a canonical board from the side-to-move perspective:
- index 23 is the moving side's head;
- indices 0..5 are its home;
- positive counts are its checkers, negative counts are the opponent's;
- after a turn, the board is half-rotated and sign-flipped.

CosmosBackgammon stores a fixed 24-point board. A canonical NardeAI index `i` maps to absolute point `side.pointAt(23 - i)`; the signed count is multiplied by `side.sign`. Off-counts are mapped from the same perspective. This is a straightforward adapter, not a reason to change the live game state.

### Feature encoding: one important mismatch

Both projects use 194 inputs (24 points × 8 unary values + 2 borne-off counters), but the fourth unary value differs:
- NardeAI: `(count - 3) / 2` when count > 3.
- Current Cosmos `NeuralPositionEvaluator.encode`: binary 1 when count > 3.

Therefore the existing Cosmos encoder is **not bit-compatible** with NardeAI checkpoints. Feeding current Cosmos features into an upstream checkpoint would silently corrupt inference. Preserve the existing encoder and its trained weights; add a separate NardeAI-compatible encoder for any approved external checkpoint or distilled dataset.

### Rules: mostly aligned, but validate edge cases

Both engines implement no hitting, maximum dice use, the larger-die rule, a six-prime restriction, head limits, and bear-off overshoot. NardeAI explicitly permits two checkers off the head on a player's first turn for doubles 3-3, 4-4, or 6-6. Cosmos has a corresponding first-turn flag for the second player after the opening roll.

Before importing teacher positions, build parity fixtures for:
- initial position and canonical side flip;
- first-turn head doubles and ordinary later-turn head limit;
- six-prime legality, including whether an opponent checker has passed the prime;
- all-home bear-off and overshoot;
- maximal dice use and larger-die tie-break;
- terminal scoring.

Scoring differs: NardeAI's result is single=1 or mars=2; Cosmos also classifies home mars and cox as 3/4. The teacher's move policy may still be useful, but its terminal targets are not an exact match for Cosmos scoring.

## Recommended integration route

1. Obtain written permission / license terms for source and model weights.
2. Build a small, isolated Python teacher adapter using NardeAI's own rules and inference. Do not copy its game engine into the Android app.
3. Export labelled positions in a documented neutral format (canonical 194 features plus target, side, game id, seed, source checkpoint and teacher config).
4. Add a Kotlin importer and train Cosmos 64/128 independently on the same game-level train/validation/test split. Do not mix in weak self-play labels at the start.
5. Compare against Bot 5 and the upstream teacher with paired dice, side swaps, and sufficient games. Keep all existing Cosmos weights and Bot 5 as fallbacks.
6. Only after an independently verified improvement, integrate the best Cosmos network into the production search path.

## Guardrails

- No changes to the production bot or current checkpoint files in this audit.
- No build, test, training run, or tournament was started.
- Upstream ratings and training claims are treated as author-reported until reproduced.
