# NardeAI teacher bridge for Cosmos 64/128

This is a separate offline pipeline for the experimental Cosmos 64- and 128-wide
student networks. It does not modify the production bot, Bot 5, Alice's dataset,
the Alice V2 model, or existing model snapshots.

Keep the NardeAI checkout and checkpoint outside the Cosmos repository. Review
the upstream repository's license and checkpoint terms before redistributing
code, weights, or derived artifacts.

## Data flow

1. Export a dedicated raw position CSV to
   `app/build/nardeai-student-dataset/nardeai-student-positions.csv`.
2. Label those positions with the NardeAI gen2 2-ply expectiminimax teacher.
3. Train independent 64 and 128 MLPs from the same labelled CSV and the same
   game-level train/validation/test split.
4. Keep both generated snapshots separate from production assets until they
   pass independent strength testing.

The dedicated export has its own Gradle properties and output directory. It
does not read or overwrite `alice-teacher-dataset`. It samples a balanced, deterministic mix of Cosmos Bot 3/4/5 matchups (with both colour assignments) and uses `game_id` for leakage-safe splits. The separate Alice exporter keeps its original default Bot 5 vs Bot 5 behaviour.
The CSV's original `target` is only a temporary Cosmos search value; the
NardeAI labeller overwrites it before student training.

## 1. Export student positions

From the CosmosBackgammon repository root:

```bash
gradle testDebugUnitTest -Dcosmos.nardeai.student.dataset.positions=3000
```

Optional properties:

- `cosmos.nardeai.student.dataset.seed` (default `20261209`)
- `cosmos.nardeai.student.dataset.maxGames` (default `2000`)
- `cosmos.nardeai.student.dataset.maxTurns` (default `700`)
- `cosmos.nardeai.student.dataset.sampleEvery` (default `2`)

This is an opt-in export test; ordinary test runs skip it. The generated
position CSV and report are stored under
`app/build/nardeai-student-dataset/`.

PowerShell on Windows accepts the same Gradle property:

```powershell
gradle testDebugUnitTest "-Dcosmos.nardeai.student.dataset.positions=3000"
```

## 2. Prepare NardeAI

Use a separate local NardeAI checkout and its gen2 raw MLP checkpoint. Install
the optional dependencies in the Python environment used for labelling:

```bash
cd ../NardeAI
pip install -e ".[rl]"
```

The labeller expects a raw 194-feature checkpoint. Transformer, CNN, and
extended-feature checkpoints are not accepted by this adapter.

## 3. Label with the preferred 2-ply teacher

Run from the CosmosBackgammon repository root:

```bash
python tools/nardeai_teacher/label_dataset_search.py \
  --nardeai-root ../NardeAI \
  --checkpoint ../NardeAI/checkpoints/gen/gen2.pt \
  --input app/build/nardeai-student-dataset/nardeai-student-positions.csv \
  --output app/build/nardeai-student-dataset/nardeai-teacher-labelled.csv \
  --top-k 6 \
  --max-rows 40
```

Inspect the pilot CSV before labelling the full dataset. If its rows are valid,
repeat the command without `--max-rows 40` and use a new output file or overwrite
the pilot output intentionally.

The search labeller reconstructs each canonical board from the 194 features,
evaluates all 21 distinct dice outcomes with exact probabilities, and queries
NardeAI's expectiminimax agent (`depth=1`, `top_k=6`) for each rolled state.
It records the mode in `teacher_search`. This is a gen2 2-ply search teacher;
it is not the deeper gen3 system.

The alternative `label_dataset.py` performs static 1-ply network evaluation.
It is retained for comparison, but the trainer rejects static labels by default.
To deliberately train on that weaker target, pass
`--allow-static-teacher` to the trainer.

## 4. Train independent 64 and 128 students

```bash
python tools/nardeai_teacher/train_models.py \
  --input app/build/nardeai-student-dataset/nardeai-teacher-labelled.csv \
  --output-dir app/build/nardeai-student-models \
  --device cpu
```

Architectures:

- 64: `194 -> 64 -> 64 -> tanh(1)`
- 128: `194 -> 128 -> 128 -> tanh(1)`

Both models use the same labelled rows and game-level split, but have separate
initialization, optimizer state, and output weights. Train/validation/test are
split by whole `game_id` groups, never by individual positions. The held-out
test set is not used for early stopping.

The trainer checks that the file contains finite 194-feature rows, the expected
NardeAI encoding marker, normalized-equity labels, one consistent teacher
checkpoint, and one consistent teacher search mode. The search labeller records
the checkpoint SHA-256 in `teacher_source`, so two different checkpoint files
cannot silently be mixed. Mixed teacher modes or checkpoints are rejected.

Training applies a zero-sum symmetry augmentation by rotating the board 12
points, swapping own/opponent feature channels and borne-off counts, and
negating the equity. Augmentation is applied only after the game-level split
and only to the training partition; validation and test remain unaugmented.
The manifest reports effective row counts and held-out mirror-symmetry error.

Outputs:

- `cosmos-narde-mlp-64.txt`
- `cosmos-narde-mlp-128.txt`
- `training_manifest.json`

Snapshots use `COSMOS_NARDE_MLP_NARDEAI_V1`. The Android loader reads that
marker and applies NardeAI's scaled overflow feature. Existing
`COSMOS_NARDE_MLP_V1` snapshots continue to use the original binary overflow
encoder. No existing weights are overwritten.

## Target meaning

The teacher target is side-to-move equity in `[-1, 1]`, not calibrated win
probability. The student uses a tanh output in the same range. Do not compare
these metrics with V2 probability Brier scores.

## Validation boundary

A low validation/test MSE only measures agreement with the teacher. It does
not prove the student is stronger than Cosmos Bot 5. Keep the student snapshots
experimental until a separate paired tournament against frozen Bot 5 and other
baselines demonstrates strength without regressions.

No model is automatically installed into the app or connected to the production
bot by this pipeline. The separate Kotlin 128 V2 training workflow is manual-only
so ordinary code pushes do not unexpectedly start expensive training.


## 5. Train Alice64 V2 from the same teacher labels

Alice has a different inference contract from the two V1 students: it consumes
legacy binary-overflow features and emits a sigmoid logit
(`COSMOS_NARDE_MLP_V2 / SIGMOID_LOGIT`). It must not load a NardeAI V1
snapshot or overwrite the existing Alice weights.

After the same Gen2-labelled CSV has been used for Nova64 and Orion128, train
Alice separately with the identical split seed:

```bash
python tools/nardeai_teacher/train_alice.py \
  --input app/build/nardeai-student-dataset/nardeai-teacher-labelled.csv \
  --output-dir app/build/nardeai-student-models \
  --seed 20261208 \
  --epochs 120 \
  --patience 14 \
  --batch-size 512 \
  --device cpu
```

The adapter converts NardeAI's scaled overflow channels to Alice's binary
overflow flags, preserving all other board features and borne-off counters.
It trains `194 -> 64 -> 64 -> logit` with BCE-with-logits against
`p=(equity+1)/2`, then exports the exact format parsed by
`AliceEnsembleEvaluator.deserialize()`. This is a normalized teacher-equity
mapping, not a calibrated probability of winning a complete game.

The same sorted game IDs and split seed produce the same train/validation/test
game partition used by `train_models.py`. Mirror augmentation is train-only.
The script refuses to overwrite an existing Alice snapshot or manifest.

Outputs:
- `cosmos-narde-mlp-alice64-v2-logit.txt`
- `alice64-training-manifest.json`

All three snapshots remain experimental. Teacher-agreement loss alone does
not prove playing strength; promotion requires a separate paired benchmark
against frozen original snapshots and Bot 5.
