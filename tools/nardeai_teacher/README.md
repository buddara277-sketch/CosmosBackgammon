# NardeAI teacher bridge

This is an offline dataset-labelling bridge. It does not add NardeAI code or
checkpoints to CosmosBackgammon and does not change the production bot.

## What it currently supports

- Cosmos CSV produced by `TeacherDatasetExporter`.
- NardeAI's `raw` MLP checkpoints with 194 input features.
- CPU inference; CUDA can be selected when available.
- Batched inference and a new output CSV. The input file is never overwritten.

The exporter now uses `encodeNardeAiCompatible`, preserving the legacy encoder
for existing Cosmos snapshots. The 194 inputs must be in NardeAI's canonical
side-to-move orientation and use its overflow feature `(count - 3) / 2`.

## Important target semantics

NardeAI's value network predicts **side-to-move equity in [-1, 1]**, not a
calibrated probability of winning. The bridge preserves this as
`teacher_equity` and also writes `target = (teacher_equity + 1) / 2` so it
fits the current Cosmos V2 trainer's [0, 1] target range.

That `target` is **normalized equity**, not win probability. When a trained
Cosmos V2 output is used as a search value, convert it back with
`value = 2 * output - 1`. Do not report its Brier score as probability
calibration.

## Setup

Keep the NardeAI checkout and checkpoint outside the Cosmos repository. Install
its optional RL dependencies in the Python environment used for labelling:

```bash
cd ../NardeAI
pip install -e ".[rl]"
```

## Label a dataset

From the CosmosBackgammon repository root:

```bash
python tools/nardeai_teacher/label_dataset.py \
  --nardeai-root ../NardeAI \
  --checkpoint ../NardeAI/checkpoints/gen/gen2.pt \
  --input cosmos_positions.csv \
  --output cosmos_nardeai_teacher.csv \
  --batch-size 2048 \
  --device cpu
```

The script currently evaluates the checkpoint's **static value network (1-ply
leaf evaluation)**. It does not reproduce the stronger published gen3 rating,
which uses the gen2 network with deeper expectiminimax search. A separate
search-labelled bridge is still required before claiming that Cosmos has been
distilled from the gen3-strength teacher.

## Dataset discipline

Split train/validation/test by `game_id`, never by individual rows. Keep
`outcome`, `phase`, `game_id`, `turn`, and `side` columns for auditing.
Use the same labelled dataset for the 64 and 128 networks, but train and save
their weights independently.

Do not mix weak Cosmos self-play targets into the initial teacher-distillation
dataset. Keep the existing Bot 5 and all prior checkpoints as untouched
baselines.

## Execution status

This bridge and the feature-export change are code-only. No checkpoint was
downloaded, no model was loaded, and no build, test, training run, or tournament
was started.
