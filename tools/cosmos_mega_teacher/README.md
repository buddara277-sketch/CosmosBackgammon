# Cosmos Mega Teacher — experimental foundation

This isolated research lab does not replace the Android game engine, `Rules.kt`, Bot5, or any shipped model.

## Rules boundary

The standalone JVM bridge compiles the original Kotlin source files `Game.kt`, `Rules.kt`, and `ExpertSearch.kt` directly. No copies or Python reimplementations of game rules are introduced. `Rules.kt` remains the sole authority for legal full-turn sequences, maximal-dice use, opening exceptions, and applying moves.

## ExpertSearch adapter

The first live strategy is `ExpertSearchStrategy`:
- Python sends an immutable position and complete candidate paths.
- The Kotlin bridge independently regenerates legal paths through `Rules.legalMovePaths` and rejects any supplied path that is not a legal full-turn sequence.
- The original ExpertSearch evaluator/search scores up to 18 distinct root positions within its 120 ms search budget.
- Python maps bridge candidate IDs into the Strategy Council contract.
- Candidates outside the ExpertSearch root shortlist are abstentions, not zero-valued scores.

The research API is separate from the game's existing `chooseMove()` call and does not change Bot5 runtime behavior. Internal raw equity is normalized with `tanh(score / 500)` for the Council's [-1, 1] contract.

## Build and run

From the repository root, with JDK 17 and the Gradle wrapper:

```bash
./gradlew -q :megaTeacherBridge:run
```

The bridge reads one tab-separated request from stdin and writes one tab-separated response to stdout. The Python adapter invokes it through Gradle; Windows uses `gradlew.bat`.

No Android APK task is involved. The JVM module compiles only the three shared engine files plus its bridge entry point.

## Python interface

Create an `AnalysisRequest` with full-turn candidates and call:

```python
from cosmos_mega_teacher.strategies.expert_search import ExpertSearchStrategy

result = ExpertSearchStrategy().analyze(request)
```

Set `COSMOS_MEGA_TEACHER_GRADLE_COMMAND` to override the Gradle executable path.

## Integrity constraints

- Candidate IDs are unique; candidate paths are complete turns.
- Python strategies score candidates; they never invent or apply moves.
- Scores are from the side-to-move perspective.
- A missing score is an explicit abstention.
- Dataset splits must be by whole game IDs to prevent position leakage.

No APK build, model training, or tournament is part of this milestone.
