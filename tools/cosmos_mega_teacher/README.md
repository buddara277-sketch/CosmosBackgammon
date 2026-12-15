# Cosmos Mega Teacher — experimental foundation

This isolated research lab does not replace the Android game engine, \`Rules.kt\`, Bot5, or any shipped model.

## Rules boundary

The standalone JVM bridge compiles the original Kotlin source files \`Game.kt\`, \`Rules.kt\`, and \`ExpertSearch.kt\` directly. No copies or Python reimplementations of game rules are introduced. \`Rules.kt\` remains the sole authority for legal full-turn sequences, maximal-dice use, opening exceptions, and applying moves.

## ExpertSearch adapter

The first live strategy is \`ExpertSearchStrategy\`:
- Python sends an immutable position and complete candidate paths.
- The Kotlin bridge independently regenerates legal paths through \`Rules.legalMovePaths\` and rejects any supplied path that is not a legal full-turn sequence.
- The original ExpertSearch evaluator/search scores up to 18 distinct root positions within its 120 ms search budget.
- Python maps bridge candidate IDs into the Strategy Council contract.
- Candidates outside the ExpertSearch root shortlist are abstentions, not zero-valued scores.

The research API is separate from the game's existing \`chooseMove()\` call and does not change Bot5 runtime behavior. Internal raw equity is normalized with \`tanh(score / 500)\` for the Council's [-1, 1] contract.

## Build and run

From the repository root, with JDK 17 and the Gradle wrapper:

\`\`\`bash
./gradlew -q :megaTeacherBridge:run
\`\`\`

The bridge reads one tab-separated request from stdin and writes one tab-separated response to stdout. The Python adapter invokes it through Gradle; Windows uses \`gradlew.bat\`.

No Android APK task is involved. The JVM module compiles only the three shared engine files plus its bridge entry point.

## Python interface

Create an \`AnalysisRequest\` with full-turn candidates and call:

\`\`\`python
from cosmos_mega_teacher.strategies.expert_search import ExpertSearchStrategy

result = ExpertSearchStrategy().analyze(request)
\`\`\`

Set \`COSMOS_MEGA_TEACHER_GRADLE_COMMAND\` to override the Gradle executable path.

## Integrity constraints

- Candidate IDs are unique; candidate paths are complete turns.
- Python strategies score candidates; they never invent or apply moves.
- Scores are from the side-to-move perspective.
- A missing score is an explicit abstention.
- Dataset splits must be by whole game IDs to prevent position leakage.

No APK build, model training, or tournament is part of this milestone.

## Read-only archived game-log adapter

\`cosmos_mega_teacher.game_log.read_game_log(path)\` reads UTF-8 JSONL archives using the versioned interchange schema from \`dataset_io.py\`. It never writes to the source file.

The adapter requires complete game metadata, a full position snapshot, dice, and recorded complete legal candidate paths. It rejects incomplete games, conflicting metadata for the same game, duplicate position IDs, non-increasing ply indexes, malformed records, duplicate JSON object keys, non-finite numeric constants, and unsupported schema versions. The JSONL parser is strict: ambiguous duplicate keys are not silently resolved by keeping the last value. The import report includes the SHA-256 hash of the exact source bytes and counts by game. Dataset split validation is game-level, so positions from one game cannot leak across train/validation/test partitions.

Important: the legacy \`TeacherDatasetExporter.kt\` CSV stores neural features and labels but not the complete analysis state, so it is not importable here. The newer \`cosmos_mega_teacher_turn_v1\` JSONL serializer stores board state and dice but currently omits legal candidate paths and uses a different envelope from \`cosmos-mega-teacher-jsonl\`. It is also not importable by \`game_log.read_game_log\`. Neither format may be registered or used for training until the Kotlin exporter emits the canonical schema with every legal full-turn candidate. No reconstruction or guessed moves are permitted.

Example:

\`\`\`python
from cosmos_mega_teacher.game_log import read_game_log

entries, report = read_game_log("archive/game-log.jsonl")
print(report.games, report.entries, report.source_sha256)
\`\`\`

This import is read-only. It does not generate positions, invoke teachers, train models, or start tournaments.

## Full-fidelity game export

\`TeacherDatasetExporter.generateJsonl(...)\` is an explicit research-only entry point in the Android source tree. It reuses the existing production Rules and bot game simulation, captures the position before each sampled turn (including the opening), the dice, side to move, and opening/head-move exception state, then delegates candidate generation and deterministic JSON encoding to MegaTeacherGameLogExporter.

The current JSONL serializer includes completed-game provenance, board snapshots, borne-off counts and dice, but it does not yet serialize legal candidate paths or the canonical dataset envelope. It is therefore an intermediate archive only, not a valid input to the Python dataset registry. The next exporter change must attach every complete path from Rules.legalMovePaths, map borne-off destinations from Kotlin -1 to interchange point 24, and emit the exact cosmos-mega-teacher-jsonl schema. Positions with no legal candidate must be omitted.

The function returns a JsonlReport; it does not write a file unless the caller explicitly passes that report to writeJsonl(file, report). It is not called by application startup. sourceReference, engineVersion, and sourceCommit are mandatory caller-supplied provenance; they must describe the actual run and exact engine revision. The legacy CSV exporter remains unchanged in output format.

No export was executed during implementation. No game simulation, training, tournament, APK build, or production deployment was started.

The isolated bridge validation also compiles TeacherDatasetExporter against compile-only fixtures and runs MegaTeacherExporterContractTest; this does not execute the game generator. A CI interoperability test passes the exact JSON line emitted by the Kotlin production encoder into the Python reader and checks that Python's canonical re-serialization is byte-identical.

## Dataset registration and version control

Registration is a separate, explicit filesystem operation. It does not run during application startup or CI and does not discover or import data automatically.

Example:

\`\`\`python
from cosmos_mega_teacher.registry import register_dataset, verify_registered_dataset

registration = register_dataset(
    "archive/approved-game-log.jsonl",
    "research/datasets",
    dataset_name="selfplay-baseline",
    dataset_version="v1",
)
manifest = verify_registered_dataset(registration.directory)
print(manifest.source_sha256, manifest.games, manifest.entries)
\`\`\`

Before registration, the archive is fully parsed and checked for completed games, consistent per-game provenance, unique position IDs and strictly increasing ply indexes. Registration copies the exact source bytes and writes a canonical manifest with schema version, dataset identity, SHA-256 digest, record count, game count and per-game position counts. The manifest is written last as the registration marker.

A dataset name/version pair is reserved using exclusive directory creation. Existing versions are never overwritten; changed data requires a new version. The catalogue reader verifies every registered version and fails closed if any entry is damaged.

The registry is append-only by API policy, not a cryptographic or OS-level immutability guarantee. Filesystem administrators can still alter files; the verifier detects content changes when the registered archive is checked.

No dataset was registered and no source game archive was generated during this work.

## Teacher Council: independent opinions and disagreement

\`StrategyCouncil\` evaluates each configured strategy against the same immutable \`AnalysisRequest\`. It validates strategy identity and candidate IDs, preserves per-strategy rankings, scores and diagnostics, and represents outcomes explicitly: \`scored\`, \`abstained\`, or \`error\`. An abstention is never converted to a zero score. A failing strategy is recorded without discarding healthy strategies' opinions.

The report also contains top-choice vote counts, number of participating, abstaining and failed strategies, a transparent plurality agreement ratio, and a consensus candidate only when there is a unique plurality leader. A tied plurality has no consensus. This summary is a vote over top-ranked candidates, not an average of raw scores. It is not a calibrated probability or equity estimate.

Strategies with incomparable score scales remain independent. Calibration, teacher weighting, automatic label acceptance and training-data promotion are deliberately out of scope until there is a held-out calibration dataset and evaluation protocol. No production bot or model is changed by the Council.

## Teacher Labeling Pipeline: explicit batch, audit trail and review gates

\`label_pipeline.py\` adds an explicit offline labeling operation for an already validated sequence of \`DatasetEntry\` records. The caller supplies the dataset identity, a search-configuration string and the exact teacher strategy objects to invoke. No strategy is started by import, application startup, CI or dataset registration.

Each batch records:
- exact SHA-256 fingerprint of canonical source JSONL, dataset name and version;
- teacher name/version identities and search configuration;
- one outcome per position and teacher, with candidate scores, diagnostics and an explicit \`scored\`, \`abstained\` or \`error\` status;
- deterministic ordering and a strict JSONL representation with duplicate-key and schema checks.

\`merge_label_batch\` is a pure operation. It requires the exact source fingerprint, complete position/teacher coverage, known position and candidate IDs, and no existing label for the same teacher/version. It rejects partial, foreign, stale or repeated batches rather than silently overwriting labels. Error and abstention outcomes remain explicit; neither becomes a zero score. The source entries and archive are never modified in place.

\`assess_label_quality\` reports scored, abstained and error counts, coverage and configurable review thresholds. Passing these thresholds only means the batch is ready for human review; it does not approve labels, calibrate incomparable teacher scores, promote a dataset or start training.

No teacher batch was run, no dataset was labeled or merged, and no model training, tournament, game generation, APK build or production deployment was started.


## Training Data Preparation: deterministic pairwise preference artifact

\`training_data.py\` converts reviewed, merged teacher labels into a deterministic pairwise preference dataset. It does not train a model or execute a teacher.

Preparation requires an explicit dataset name/version, one exact teacher name/version, its exact search configuration, and a fixed split seed. Teacher scores are never averaged across experts. The selected teacher's scores are compared only between candidates from the same position, producing a preferred-candidate / other-candidate pair with a positive score margin. Ties within the configured tolerance are omitted rather than assigned an arbitrary winner.

Only positions with a \`scored\` label from the selected teacher/configuration and complete coverage of every legal candidate are eligible. Missing labels, abstentions, errors, mismatched search configurations and incomplete candidate coverage are counted and excluded. Positions where all candidate scores tie produce no pairwise example.

Train/validation/test assignment is deterministic from the split seed and game ID. A whole game belongs to exactly one split; position-level random splitting is not supported. At least three distinct source games are required, and all three output splits must contain pairwise examples. By default, no more than 128 positions per game are selected using deterministic even spacing, preventing a small number of long games from dominating the artifact.

The output JSONL begins with a manifest containing source SHA-256, dataset and teacher provenance, search configuration, split seed/ratios, per-game split assignments, preparation counts and settings. Each following record contains the complete move sequences for a same-position pairwise preference. The artifact SHA-256 is available on the returned bundle. \`write_training_bundle(bundle, path)\` writes it once and refuses to overwrite an existing file.

Example:

\`\`\`python
from cosmos_mega_teacher.game_log import read_game_log
from cosmos_mega_teacher.training_data import prepare_training_data, write_training_bundle

entries, _ = read_game_log("research/datasets/selfplay-baseline/v1/dataset.jsonl")
bundle = prepare_training_data(
    entries,
    dataset_name="selfplay-baseline",
    dataset_version="v1",
    teacher_name="ExpertSearch",
    teacher_version="kotlin-v1",
    search_config="depth=3;budget_ms=120",
    split_seed="experiment-2026-01",
)
print(bundle.report, bundle.artifact_sha256)
write_training_bundle(bundle, "research/training/selfplay-baseline-v1.jsonl")
\`\`\`

This stage only prepares a candidate-ranking artifact. It does not accept or promote labels, calibrate teachers, choose a production model, train weights, run validation inference, start tournaments, generate games, build an APK or deploy anything.


## Training Run Planning: explicit configuration and dry-run plan only

training_plan.py validates the hyperparameters for a future pairwise-ranking experiment and creates a deterministic, provenance-bound plan. It records the exact prepared-data SHA-256, dataset and teacher versions, search configuration, split seed, model family, hidden-layer widths, optimizer settings, training seed/device, examples and games per split, and calculated optimizer-step count.

The initial supported plan is intentionally narrow: a pairwise MLP with a pairwise-logistic objective and AdamW optimizer. Unsupported model families, optimizers, devices, invalid dimensions, non-finite learning rates, and invalid batch/epoch settings are rejected. The plan ID is a SHA-256 fingerprint of the prepared artifact and full hyperparameter configuration; changing either produces a different ID.

Example:

    from cosmos_mega_teacher.training_plan import TrainingRunConfig, create_training_plan

    config = TrainingRunConfig(
        hidden_layers=(128, 64),
        learning_rate=0.001,
        batch_size=256,
        epochs=20,
        seed=20261207,
    )
    plan = create_training_plan(bundle, config)
    print(plan.plan_id, plan.to_json())

This planner remains a dry-run contract: creating a plan does not train, evaluate, save weights, or launch a job. The neural model and explicit execution engine are documented in the following section. Validation/test counts are recorded for provenance; the optimizer is restricted to the train split.


## State-action Feature Encoding: versioned, fixed-width input

The pairwise-preference artifact must retain the complete source position, not just the candidate paths. Each preference record therefore stores the 24-point board, borne-off counts, side to move, dice, head-move count and the two-from-head exception flag alongside both complete candidate sequences. This preserves the exact state needed to encode each alternative and prevents reconstructing missing state from labels.

\`feature_encoding.py\` maps each candidate into a fixed-width 294-value vector (schema \`cosmos-mega-teacher-state-action/v2\`):
- 24 own-checker point counts and 24 opponent-checker point counts, normalized by 15;
- own/opponent borne-off counts, normalized by 15;
- six dice-count features, normalized by four;
- head-move count and the opening exception flag;
- 12 candidate-conditioned strategic features: occupied points, excess stacks, maximum primes, legal prime-extension potential, accessible home entries and checkers trapped behind a six-point blockade, for both sides;
- four ordered move slots, each with one-hot source point (24), destination (25, including a dedicated borne-off slot), die (6), and active mask (1).

Board points are rotated into the side-to-move's route coordinates using the exact convention from \`Game.kt\`: White's head is point 0, Black's is point 12, and both sides advance in increasing progress order. The encoder does not implement movement, bearing-off legality, maximal-dice rules or candidate generation. Candidate legality remains the responsibility of the Kotlin \`Rules.kt\` engine and the existing validated dataset pipeline.

\`encode_training_bundle(bundle)\` returns deterministic preferred/other feature-vector pairs with the original split, position/game IDs and teacher score margin. It performs no tensor allocation, model inference, training, file writing or device selection. No training artifact or model weights are produced by this stage.


## Neural Training Engine: offline pairwise MLP

The research implementation now includes a shared state-action scorer and an explicit pairwise training engine:

- `model.py` builds one MLP that maps each 294-value state-action vector to a scalar score. Both candidates in a preference pair use the same network and weights.
- `objective.py` defines the pairwise logistic objective, `softplus(score_other - score_preferred)`. A higher score for the teacher-preferred candidate reduces the loss.
- `training_engine.py` provides pure preflight validation, the explicit `train_model(bundle, plan, output_root)` entry point, and a SHA-256-verifying `load_checkpoint(...)` loader that uses PyTorch's weights-only mode.
- The optimizer uses AdamW and the seed, hidden-layer widths, batch size, epoch count, device, learning rate and weight decay recorded in the immutable training plan.
- Only train examples enter optimizer batches. Validation examples are used to track loss and select the best checkpoint. Test examples are not encoded into tensors, scored, or used by the training engine.
- Each completed run writes a new directory named by the plan SHA-256. Existing run directories are never overwritten. The checkpoint has a SHA-256 digest; metadata records the exact data, teacher, search, feature-schema and hyperparameter provenance.
- PyTorch is optional for dataset preparation and validation. Install the `training` extra only in an environment intended to execute neural training: `pip install -e ".[training]"`.

**Execution boundary:** the engine is implemented but has not been invoked. No real dataset has been trained, no weights have been created, and no model has been evaluated on the test split or promoted. The CI checks compile the bridge and validate Python contracts; they do not call `train_model`. Production bots and model snapshots remain untouched.


## Portable inference and Alice research adapter

`model_export.py` exports a verified PyTorch checkpoint into the deterministic `COSMOS_MEGA_TEACHER_MLP_V1` text format. Export verifies the checkpoint SHA-256 and exact feature schema, records plan/data/checkpoint hashes, and refuses to overwrite an existing artifact. It does not train or modify a checkpoint.

The Kotlin `MegaTeacherActionRanker` reads that format and evaluates the same 294 state-action features as `feature_encoding.py`. The Python and Kotlin strategic encoders must remain numerically identical: prime extensions cannot wrap around the board or land on opponent-occupied points; blockades are linear in each side's direction; and a home-entry destination must be empty for both sides. Regression tests cover these edge cases and color-mirror symmetry. The bridge compiles the original `Game.kt`, `Rules.kt`, Alice evaluator and expectiminimax implementation; it does not build an APK.

`NeuralExpectiminimax.chooseMoveWithTeacher(...)` is an explicit research-only adapter. It keeps Alice's value evaluator and lookahead, then adds a small standardized Mega Teacher preference to the root legal full-turn candidates. A weight of zero is the Alice-only ablation. Existing `chooseMove()`, Alice weights, production bots and the five-contestant tournament are unchanged.

This is an integration prototype, not a trained or tested stronger Alice. No checkpoint has been exported, no game has been generated, no training or tournament has been run, and no APK has been built.
