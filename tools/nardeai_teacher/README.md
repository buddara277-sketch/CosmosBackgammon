# NardeAI teacher bridge for Cosmos 64/128

This is a separate offline pipeline for experimental Cosmos 64- and 128-wide student networks. It does not modify the production bot, Bot 5, Alice's dataset, Alice V2, or existing model snapshots.

## Data flow

1. Export a dedicated raw position CSV to app/build/nardeai-student-dataset/nardeai-student-positions.csv.
2. Label those positions with the NardeAI gen2 checkpoint using either gen2 2-ply search or the stronger gen3 3-ply search.
3. Train independent 64- and 128-wide MLPs with game-level train/validation/test splits.
4. Keep both snapshots experimental until independent strength testing passes.

The exporter uses a balanced deterministic mix of Cosmos Bot 3/4/5 matchups with both colour assignments. Bot 5 is only one source of position diversity here; it is not the strength benchmark or the teacher. The separate Alice exporter retains its original Bot 5 vs Bot 5 behavior.

## 1. Export positions

From the repository root:

```powershell
gradle testDebugUnitTest "-Dcosmos.nardeai.student.dataset.positions=1200"
```

Optional properties control seed, maximum games, turns per game, and sampling interval. The dedicated exporter writes to app/build/nardeai-student-dataset/ and uses game_id for leakage-safe splits.

## 2. Prepare NardeAI

Use a separate local NardeAI checkout and its gen2 raw MLP checkpoint. Install its optional RL dependencies in the Python environment used for labelling:

```bash
cd ../NardeAI
pip install -e ".[rl]"
```

The adapter expects a raw 194-feature checkpoint. Transformer, CNN, and extended-feature checkpoints need a separate adapter.

## 3. Label with the stronger gen3 teacher

NardeAI gen3 is the gen2 checkpoint searched at depth=2 and top_k=3. This is a 3-ply expectiminimax configuration. It is stronger than the gen2 2-ply default, but slower.

Run a small pilot first:

```bash
python tools/nardeai_teacher/label_dataset_search.py --nardeai-root ../NardeAI --checkpoint ../NardeAI/checkpoints/gen/gen2.pt --input app/build/nardeai-student-dataset/nardeai-student-positions.csv --output app/build/nardeai-student-dataset/nardeai-teacher-pilot.csv --depth 2 --top-k 3 --max-rows 40
```

After checking the pilot output, label the full CSV with the same depth and top-k settings, changing the output path to nardeai-teacher-labelled.csv and omitting --max-rows.

Important implementation detail: the input rows are pre-roll positions. At depth=2 the adapter evaluates the pre-roll state directly through NardeAI's batched deepsearch at depth+1. Simply changing the NeuralAgent depth while continuing to call select_move_value() would silently return the 1-ply fallback value for depth>1. The adapter avoids that error and clears per-position caches to bound memory.

For the faster gen2 baseline, use --depth 1 --top-k 6. The alternative label_dataset.py performs static 1-ply network evaluation and is rejected by default.

The labeller records checkpoint SHA-256, feature encoding, target kind, and exact search mode in each output row. The trainer rejects mixed checkpoints or mixed search configurations.

## 4. Train independent students

```bash
python tools/nardeai_teacher/train_models.py --input app/build/nardeai-student-dataset/nardeai-teacher-labelled.csv --output-dir app/build/nardeai-student-models --device cpu
```

Architectures:

- 64: 194 -> 64 -> 64 -> tanh(1)
- 128: 194 -> 128 -> 128 -> tanh(1)

Both models use the same labelled rows and game-level split, but separate initialization and optimizer state. The held-out test set is not used for early stopping.

Training applies zero-sum symmetry augmentation only to the training partition: rotate the board 12 points, swap own/opponent channels and borne-off counters, and negate equity.

Outputs:

- cosmos-narde-mlp-64.txt
- cosmos-narde-mlp-128.txt
- training_manifest.json

Snapshots use COSMOS_NARDE_MLP_NARDEAI_V1. The Android loader reads that marker and applies NardeAI's scaled overflow feature. Existing COSMOS_NARDE_MLP_V1 snapshots keep their original binary overflow encoder. No existing weights are overwritten.

## Target and validation

The teacher target is side-to-move equity in [-1, 1], not calibrated win probability. A low validation/test error measures agreement with the teacher; it does not prove stronger actual play.

Do not install the snapshots into production based on MSE alone. A separate paired strength evaluation against the NardeAI gen3 teacher and other independent strong references is required.

No model is automatically installed into the app or connected to the production bot by this pipeline. The separate Kotlin 128 V2 training workflow remains manual-only.

## 5. Diagnose home clustering before changing the teacher

The diagnostic compares legal full-turn alternatives using the same pinned NardeAI value checkpoint and search configuration as the labeller. It reports whether the teacher selects home-point/stack growth without moving the furthest-back checker, and whether root top-k pruning excludes the strongest rear-progress candidate.

This is read-only with respect to models and datasets: it writes only a CSV and JSON report under the chosen output directory. It does not train, alter checkpoints, or modify game logic.

First export a position CSV if one is not already available, then run from the CosmosBackgammon repository root:

```bash
python tools/nardeai_teacher/diagnose_home_clustering.py \
  --nardeai-root ../NardeAI \
  --checkpoint ../NardeAI/checkpoints/gen/gen2.pt \
  --input app/build/nardeai-student-dataset/nardeai-student-positions.csv \
  --output-dir app/build/nardeai-student-dataset/home-clustering-diagnostic \
  --depth 2 --top-k 3
```

The default pilot samples 8 positions and 3 dice outcomes per position. Add `--mirror` to repeat every case with the exact half-board/colour mirror. To evaluate all 21 dice outcomes per sampled position, use `--rolls-per-position 21`. To search candidates that the teacher would normally discard at the root top-k stage as well, add `--audit-pruned`; this is substantially slower but is the direct test of whether root pruning discards a strategically better move.

Outputs:
- `nardeai-home-clustering-moves.csv`: one row per legal move, with 1-ply rank, top-k inclusion, search equity, pip/rear-checker progress, home-point growth, and stack deltas.
- `nardeai-home-clustering-summary.json`: aggregate selected-move rates and root-pruning indicators.

Interpretation: a tower-building move selected without rear-checker progress is a diagnostic signal, not proof of a teacher defect by itself. A pruned candidate only demonstrates a top-k failure if `--audit-pruned` shows that its deeper equity exceeds the best candidate retained by top-k. Review several positions and their mirrored colour cases before changing training labels or search policy.
