# Cosmos AI Arena — teacher, self-play and promotion

## Objective

Build a long-narde agent that learns to win, not merely imitate a fixed sequence of moves.
Human games are optional demonstrations, never a required training input.

## Two distinct teacher sources

1. **NardeAI gen3 distillation teacher** — the pinned external NardeAI checkpoint with depth-2 / top-k-3 expectiminimax search. The existing isolated workflow labels Cosmos positions with this teacher and trains Nova64, Orion128 and Aika256. It is an initial source of position-value targets, not a proof of playing strength.
2. **Cosmos Kotlin search teacher** — `LongNardeTeacherEvaluator`, which wraps the repository's own long-narde heuristic evaluator and chance-node search. It is an independent opponent/evaluator for the arena, not the NardeAI network and not an independently benchmarked grandmaster engine.

Keep these teacher identities and their reports separate.

## Arena implementation

`CosmosArenaTrainer` is an opt-in offline training component. It does not run in normal app gameplay and does not modify bundled production assets.

The game league rotates among:
- candidate vs itself (both colours controlled by the same candidate);
- candidate vs Bot 5;
- candidate vs the Kotlin search teacher;
- candidate vs a frozen previous champion, when one is supplied.

The learner's colour alternates. All moves and positions are generated through the production `Rules` implementation. The candidate uses `NeuralExpectiminimax` for move selection.

## Learning rule

The arena records the position at the start of every full turn, encoded from the side-to-move perspective. After a completed game it computes alternating-sign TD(lambda) targets:

- terminal target is +1 if the side to move at the final recorded state eventually wins, otherwise -1;
- bootstrap value changes sign when control passes to the opponent;
- lambda controls the blend between one-step bootstrap and sampled continuation.

Only positions where the candidate made the decision are added to its replay buffer. In self-play both sides contribute. In games against fixed opponents, the opponent's positions are retained for bootstrapping but are not treated as candidate decisions.

Incomplete games that hit the turn limit are discarded rather than assigned a false win/loss label.

## Manual training entry point

This is intentionally opt-in and not part of ordinary CI:

```bash
gradle testDebugUnitTest --tests ru.cosmosa27.backgammon.CosmosArenaTrainingTest \
  -Dcosmos.ai.arena.games=60 \
  -Dcosmos.ai.arena.initialModel=build/nardeai-student-models/cosmos-narde-mlp-128.txt
```

Optional properties:
- `cosmos.ai.arena.previousChampion` — frozen snapshot for league matches;
- `cosmos.ai.arena.seed`;
- `cosmos.ai.arena.maxTurns`;
- `cosmos.ai.arena.hidden`;
- `cosmos.ai.arena.searchDepth` (1 or 2);
- `cosmos.ai.arena.teacherPlies` (1 to 3);
- `cosmos.ai.arena.lambda`;
- `cosmos.ai.arena.learningRate`.

Outputs:
- `app/build/cosmos-ai-arena/cosmos-arena-candidate.txt`;
- `app/build/cosmos-ai-arena/cosmos-arena-report.txt`.

Use a teacher-distilled snapshot as the initial candidate for meaningful runs. Random initialization is useful only for smoke tests and is not a sensible competitive starting point.

## Promotion gates

A lower training loss or a higher win rate against one opponent is not enough.
Before promotion:
1. compare candidate and previous champion with paired seeds and swapped colours;
2. include Bot 5, frozen Alice64, previous champions and the search teacher in the opponent pool;
3. report confidence intervals and game counts;
4. check performance by opening, middle-game and bear-off situations;
5. require improvement over multiple independent seeds;
6. preserve all existing production weights until explicit approval.

## Current limitations / next work

- The Kotlin search teacher is heuristic-based; its strength must be measured independently.
- The current arena uses one value network and a simple replay buffer. Prioritized replay, phase-balanced sampling, richer value targets and action-ranking objectives are future experiments.
- TD(lambda) here is a first self-play baseline, not a claim that the agent has reached expert strength.
- The current NardeAI distillation workflow is separate. Do not start overlapping training runs or overwrite its artifacts while it is active.


## Repeated 1,000-game training cycles

A 1,000-game interval is one training cycle and the first measurement checkpoint, not a one-off experiment.

At the end of each cycle:
1. Save a separate checkpoint of every trainable model and the replay/training state needed to resume.
2. Run an evaluation tournament on held-out paired seeds, with colours swapped. Keep evaluation games out of the training replay.
3. Compare every model against the search teacher, the other trainable models, frozen Alice64 control and current champion.
4. Update the champion only from the evaluation results and append the event to the persistent champion ledger.
5. Start the next cycle at cycle-game 0, initializing each learner from its latest trained checkpoint. Do not reset learned weights or the all-time statistics.
6. Continue until stopped; preserve a cycle-by-cycle report and all-time champion history.

Maintain two independent counters:
- **cycle games:** 0..1,000, reset after each checkpoint;
- **lifetime training games:** cumulative across all cycles, never reset.

The ledger's gamesCompleted field is the lifetime counter. Checkpoint numbers are sequential (1, 2, 3, ...). Title wins and successful defences are lifetime counts. Bot5 is the inaugural champion; the frozen Alice64 reference remains unchanged, while any trainable Alice copy has a separate checkpoint and identity.

A checkpoint report must include the before/after comparison against the same fixed evaluation suite. A model is not declared stronger from its training-game wins alone.

**Implementation status:** the current trainer still trains one candidate per invocation and the ledger is not yet wired to a multi-model cycle controller. The repeated-cycle policy above is the target contract, not a claim that unattended continuous training is already operational.

## Championship measurements and historical ledger

`CosmosChampionLedger` stores the championship history independently from the model snapshots.

Rules:
- `Bot5` is recorded as the inaugural champion (one initial title).
- At each 1,000-completed-training-game checkpoint, the evaluation league selects a checkpoint winner.
- If a challenger takes the title, its title count increases by one and the previous champion loses the crown.
- If the current champion wins again, its successful-defence count increases; this is not counted as a new title.
- Every checkpoint is appended to the ordered history with checkpoint number, cumulative training games, previous champion, new/retained champion and decision type.
- The ledger can be serialized and restored after a workflow interruption. Its versioned tab-separated format is independent of Android and model weights.

The summary exposes, for every participant:
- total titles won;
- successful title defences;
- whether it currently holds the crown.

`CosmosChampionLedgerTest` covers title changes, defences, persistence/restore and invalid checkpoint intervals.

**Integration boundary:** the ledger component and tests are added, but the multi-model continuous league controller does not yet call it. Do not treat title counters as live until that controller is implemented and writes the serialized ledger alongside each 1,000-game checkpoint.


## Updated six-contestant championship — 1,200 games

This section supersedes the earlier 1,000-game-cycle proposal above for the first championship run.

### Contestants

1. Nova64 — trainable neural model.
2. Orion128 — trainable neural model.
3. Alice-Train — a separate trainable copy initialized from Alice64; the original Alice64 production/control snapshot is immutable.
4. Aika256 — trainable neural model.
5. Bot5 — original algorithmic baseline, never overwritten.
6. Bot5 Pro — separate algorithmic challenger with its own strategy and search.

Bot5 is the inaugural champion. Bot5 Pro is eligible to win the title like every neural model.

### Bot5 Pro strategy

Bot5Pro is a separate implementation and does not change Bot or its difficulty-5 profile. It uses production Rules and a separate bounded iterative-deepening expectiminimax search (up to three future turns within a 120 ms decision budget), with a dedicated positional evaluator using the agreed initial weights:

- 40% — race tempo / fastest progress toward home;
- 30% — breadth of occupied-point coverage;
- 20% — made points and contiguous blockade strength;
- 10% — distribution / avoidance of isolated single checkers.

These are experimental weights to measure, not assumed optimal values. The tournament report must compare Bot5 Pro directly against original Bot5 and all neural contestants.

### Exact 1,200-game schedule

Each round contains five challenger matchups against the current champion. Each matchup consists of ten games with the same dice seed paired across colours: five games as White and five as Black.

- 5 challengers × 10 games = 50 games per round.
- 24 rounds × 50 games = exactly 1,200 games.
- The current champion is excluded from the challenger list; all other five contestants challenge it in every round.
- After each round, an independent judge selects the champion from the round results under a fixed, predeclared rule. The new champion may be any of the six contestants, including Bot5 or Bot5 Pro.
- The next round starts against the newly crowned champion.
- Training weights are not reset between rounds. The championship itself is an evaluation tournament; it must not silently update contestant weights.

The judge must use paired dice and colour swaps. Ties and incomplete/invalid games must have explicit handling; no game may be silently dropped from the 1,200-game total.

### Reign and title measurements

CosmosChampionshipLedger is the ledger for this 1,200-game schedule. It records:
- title count for each contestant;
- successful title defences;
- total games spent holding the title;
- longest uninterrupted reign in games;
- current reign duration;
- round-by-round champion changes and cumulative game count.

The incumbent accrues the 50 games of a round before the round's result is applied. If it defends, its reign continues; if it loses, its reign ends and the new champion starts at zero games held. Bot5 receives the inaugural title at game 0.

### Required final report after game 1,200

- final champion and the round/game where it took the title;
- title count for every contestant;
- successful defences;
- total games held as champion and longest uninterrupted reign;
- complete champion timeline by round;
- every matchup's wins/losses, colour split, Mars / result-type split and average turns;
- confidence intervals and an independent fixed-suite comparison against Bot5, Bot5 Pro, frozen Alice64 and the search teacher where applicable;
- model snapshot identifiers and checksums, so results are reproducible.

### Implementation status

- Bot5Pro.kt, Bot5ProSearch.kt and the legal-move test have been added to feature/cosmos-ai-arena. Bot5 Pro uses its own positional evaluator while retaining a bounded search budget.
- CosmosChampionshipLedger.kt and its tests have been added for the exact 50-game round / 1,200-game accounting and reign-duration metrics.
- The multi-model controller, Alice-Train initialization/training, six-contestant championship runner and independent judge are not yet integrated. The existing NardeAI student-training workflow currently trains Nova64, Orion128 and Aika256 only.
- Do not claim the championship is running until the controller and workflow are implemented and the GitHub Actions run is visibly started. Do not overlap the currently active NardeAI student-training run.
