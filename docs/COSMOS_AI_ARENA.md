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
