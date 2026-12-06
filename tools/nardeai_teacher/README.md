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


## Train Cosmos 64 and 128 from the same labelled dataset

After the external labeller has produced `cosmos_nardeai_teacher.csv`, train
both networks independently with the same game-level split:

```bash
python tools/nardeai_teacher/train_models.py \
  --input cosmos_nardeai_teacher.csv \
  --output-dir ./build/nardeai-student-models \
  --device cpu
```

This trains two separate MLPs:

- 64: `194 -> 64 -> 64 -> tanh(1)`
- 128: `194 -> 128 -> 128 -> tanh(1)`

Both use the `COSMOS_NARDE_MLP_NARDEAI_V1` text snapshot format, which records
that inference must use the NardeAI-compatible overflow encoding. The loader
keeps the original `COSMOS_NARDE_MLP_V1` format on the legacy binary-overflow
encoder, so existing Cosmos snapshots retain their original semantics. The old
snapshots are not overwritten. The script creates:

- `cosmos-narde-mlp-64.txt`
- `cosmos-narde-mlp-128.txt`
- `training_manifest.json`

The manifest records the held-out game IDs and test metrics. Train, validation,
and test partitions are made by whole `game_id` groups to prevent positions
from the same game leaking across splits. The two networks share the same
partition and dataset but never share weights or optimizer state.

The student trainer learns NardeAI equity directly in [-1, 1], matching the
V1 tanh output. It does not use the Cosmos V2 sigmoid/probability trainer.
Do not mix its metrics with probability Brier scores.

## Current limitation

The labeller currently queries the raw MLP checkpoint as a static value
function. The published gen3 rating uses deeper expectiminimax search around
gen2; that stronger search teacher is not yet reproduced by this bridge. The
first end-to-end pass therefore gives a reproducible **gen2 value-network
distillation baseline**, not a claim of gen3-level teacher strength.


## Preferred teacher: gen2 with 2-ply expectiminimax

For the stronger teacher labels, use `label_dataset_search.py` instead of the
static labeller above. It reconstructs each canonical board from the 194 raw
features, enumerates all 21 distinct dice outcomes with their exact
probabilities, and evaluates each rolled position with NardeAI's
`NeuralAgent(mode="expecti", depth=1, top_k=6)`. The resulting target is the
pre-roll expected side-to-move equity under the gen2 2-ply search policy.

Run a small pilot first:

```bash
python tools/nardeai_teacher/label_dataset_search.py \
  --nardeai-root ../NardeAI \
  --checkpoint ../NardeAI/checkpoints/gen/gen2.pt \
  --input cosmos_positions.csv \
  --output cosmos_nardeai_teacher_search.csv \
  --top-k 6 \
  --max-rows 40
```

If the pilot output is structurally correct, label the full dataset by omitting
`--max-rows`. This is CPU-intensive: each position expands all 21 current
dice outcomes and the teacher's opponent-response search. The
`teacher_search` column records the exact mode and top-k setting.

This reproduces the gen2 2-ply style reported in NardeAI's own ratings. It is
stronger than static MLP labelling, but it is **not** the gen3 entry, which uses
a deeper search around gen2. The ratings are still the upstream author's own
benchmark and must be independently checked against Cosmos Bot 5.
