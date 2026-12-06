package ru.cosmosa27.backgammon

import java.io.File
import kotlin.random.Random

/**
 * Exports positions from completed production-rules games for external teacher distillation.
 *
 * Every row is labelled from the perspective of the side to move:
 * target  = placeholder LongNardeSearchTeacher probability in [0, 1]; replace with the external NardeAI teacher using tools/nardeai_teacher/label_dataset.py
 * outcome = actual game result from that same perspective (1 = win, 0 = loss)
 *
 * game_id is included so downstream train/validation splits can be made by whole games.
 */
internal object TeacherDatasetExporter {
    internal data class Report(
        val csv: String,
        val completedGames: Int,
        val unfinishedGames: Int,
        val rows: Int,
        val openingRows: Int,
        val middleRows: Int,
        val endgameRows: Int,
        val difficultyMix: Map<String, Int>
    )

    private data class CapturedPosition(
        val position: Position,
        val side: Side,
        val turn: Int,
        val phase: String,
        val dice: List<Int>,
        val headMoves: Int,
        val allowTwoFromHead: Boolean
    )

    private data class GameResult(
        val winner: Side,
        val positions: List<CapturedPosition>
    )

    internal data class JsonlReport(
        val jsonl: String,
        val completedGames: Int,
        val unfinishedGames: Int,
        val positions: Int
    )

    fun generateCsv(
        requestedPositions: Int = 1200,
        seed: Int = 20261208,
        maxGames: Int = 1000,
        maxTurnsPerGame: Int = 700,
        sampleEveryTurns: Int = 2,
        maxSamplesPerPhasePerGame: Int = 8,
        teacherPlies: Int = 2,
        mixedDifficulty: Boolean = false,
        includeTemporaryTeacherLabels: Boolean = true
    ): Report {
        require(requestedPositions > 0)
        require(maxGames > 0 && maxTurnsPerGame > 0)
        require(sampleEveryTurns > 0 && maxSamplesPerPhasePerGame > 0)
        require(teacherPlies in 1..3)

        val rows = mutableListOf<String>()
        val phaseCounts = mutableMapOf("opening" to 0, "middle" to 0, "endgame" to 0)
        var completedGames = 0
        var unfinishedGames = 0
        val difficultyCounts = mutableMapOf<String, Int>()

        for (gameId in 0 until maxGames) {
            if (rows.size >= requestedPositions) break

            val (whiteLevel, blackLevel) = if (mixedDifficulty) {
                when (gameId % 6) {
                    0 -> 5 to 5
                    1 -> 5 to 4
                    2 -> 4 to 5
                    3 -> 5 to 3
                    4 -> 3 to 5
                    else -> 4 to 4
                }
            } else {
                5 to 5
            }
            val difficultyKey = "$whiteLevel-vs-$blackLevel"
            difficultyCounts[difficultyKey] = (difficultyCounts[difficultyKey] ?: 0) + 1

            val result = playGame(
                gameId = gameId,
                seed = seed,
                maxTurns = maxTurnsPerGame,
                sampleEveryTurns = sampleEveryTurns,
                maxSamplesPerPhase = maxSamplesPerPhasePerGame,
                whiteLevel = whiteLevel,
                blackLevel = blackLevel,
                captureFromTurn = 0
            )

            if (result == null) {
                unfinishedGames++
                continue
            }

            completedGames++
            for (sample in result.positions) {
                if (rows.size >= requestedPositions) break
                val features = NeuralPositionEvaluator.encodeNardeAiCompatible(sample.position, sample.side)
                check(features.size == NeuralPositionEvaluator.INPUTS)

                val target = if (includeTemporaryTeacherLabels) {
                    LongNardeSearchTeacher.probability(
                        sample.position, sample.side, teacherPlies
                    ).coerceIn(0.0, 1.0)
                } else {
                    0.5 // Placeholder; the dedicated NardeAI labeller replaces it before training.
                }
                val outcome = if (result.winner == sample.side) 1 else 0

                val featureColumns = features.joinToString(",") { it.toString() }
                rows += "$featureColumns,$target,$outcome,${sample.phase},$gameId,${sample.turn},${sample.side.name}"
                phaseCounts[sample.phase] = (phaseCounts[sample.phase] ?: 0) + 1
            }
        }

        val header = buildList {
            addAll((0 until NeuralPositionEvaluator.INPUTS).map { "feature_$it" })
            addAll(listOf("target", "outcome", "phase", "game_id", "turn", "side"))
        }.joinToString(",")

        return Report(
            csv = (listOf(header) + rows).joinToString("\n", postfix = "\n"),
            completedGames = completedGames,
            unfinishedGames = unfinishedGames,
            rows = rows.size,
            openingRows = phaseCounts["opening"] ?: 0,
            middleRows = phaseCounts["middle"] ?: 0,
            endgameRows = phaseCounts["endgame"] ?: 0,
            difficultyMix = difficultyCounts.toSortedMap()
        )
    }

    /**
     * Explicit research export. Generates completed bot-vs-bot games and writes no files.
     * The caller supplies exact engine version and source commit for provenance.
     */
    fun generateJsonl(
        requestedPositions: Int,
        seed: Int,
        sourceReference: String,
        engineVersion: String,
        sourceCommit: String,
        maxGames: Int = 1000,
        maxTurnsPerGame: Int = 700,
        sampleEveryTurns: Int = 1,
        maxSamplesPerPhasePerGame: Int = 700,
        mixedDifficulty: Boolean = false
    ): JsonlReport {
        require(requestedPositions > 0 && seed >= 0)
        require(sourceReference.isNotBlank())
        require(engineVersion.isNotBlank() && sourceCommit.isNotBlank())
        require(maxGames > 0 && maxTurnsPerGame > 0)
        require(sampleEveryTurns > 0 && maxSamplesPerPhasePerGame > 0)

        val lines = mutableListOf<String>()
        var completed = 0
        var unfinished = 0

        for (gameIndex in 0 until maxGames) {
            if (lines.size >= requestedPositions) break
            val (whiteLevel, blackLevel) = if (mixedDifficulty) {
                when (gameIndex % 6) {
                    0 -> 5 to 5
                    1 -> 5 to 4
                    2 -> 4 to 5
                    3 -> 5 to 3
                    4 -> 3 to 5
                    else -> 4 to 4
                }
            } else 5 to 5

            val result = playGame(
                gameId = gameIndex,
                seed = seed,
                maxTurns = maxTurnsPerGame,
                sampleEveryTurns = sampleEveryTurns,
                maxSamplesPerPhase = maxSamplesPerPhasePerGame,
                whiteLevel = whiteLevel,
                blackLevel = blackLevel
            )
            if (result == null) {
                unfinished++
                continue
            }
            completed++

            val provenance = MegaTeacherGameLogExporter.GameProvenance(
                gameId = "teacher-export-\${seed}-\${gameIndex}",
                source = "self_play",
                sourceReference = sourceReference,
                engineVersion = engineVersion,
                sourceCommit = sourceCommit,
                whitePlayerId = "Bot-level-\${whiteLevel}",
                blackPlayerId = "Bot-level-\${blackLevel}",
                diceSeed = seed.toLong() + gameIndex.toLong() * 7919L,
                result = if (result.winner == Side.WHITE) "WHITE_WIN" else "BLACK_WIN",
                completed = true
            )
            val captured = result.positions.map { sample ->
                MegaTeacherGameLogExporter.CapturedTurn(
                    plyIndex = sample.turn,
                    position = sample.position,
                    sideToMove = sample.side,
                    dice = sample.dice,
                    headMoves = sample.headMoves,
                    allowTwoFromHead = sample.allowTwoFromHead
                )
            }
            lines += MegaTeacherGameLogExporter
                .encodeCompletedGame(provenance, captured)
                .take(requestedPositions - lines.size)
        }

        return JsonlReport(
            jsonl = if (lines.isEmpty()) "" else lines.joinToString("\n", postfix = "\n"),
            completedGames = completed,
            unfinishedGames = unfinished,
            positions = lines.size
        )
    }

    fun writeJsonl(file: File, report: JsonlReport) {
        file.parentFile?.mkdirs()
        file.writeText(report.jsonl, Charsets.UTF_8)
    }

    fun writeCsv(file: File, report: Report) {
        file.parentFile?.mkdirs()
        file.writeText(report.csv, Charsets.UTF_8)
    }

    private fun playGame(
        gameId: Int,
        seed: Int,
        maxTurns: Int,
        sampleEveryTurns: Int,
        maxSamplesPerPhase: Int,
        whiteLevel: Int,
        blackLevel: Int,
        captureFromTurn: Int = 2
    ): GameResult? {
        Bot.resetOpponentStyle()
        val random = Random(seed + gameId * 7919)
        var position = Position.initial()

        var openingA = random.nextInt(1, 7)
        var openingB = random.nextInt(1, 7)
        while (openingA == openingB) {
            openingA = random.nextInt(1, 7)
            openingB = random.nextInt(1, 7)
        }

        val openingSide = if (openingA > openingB) Side.WHITE else Side.BLACK
        var side = openingSide
        var dice = listOf(openingA, openingB)
        var secondPlayerFirstTurnPending = true
        var turns = 0
        val captured = mutableListOf<CapturedPosition>()
        val phaseCounts = mutableMapOf("opening" to 0, "middle" to 0, "endgame" to 0)

        while (turns < maxTurns &&
            position.off(Side.WHITE) < 15 &&
            position.off(Side.BLACK) < 15
        ) {
            val phase = when {
                turns < 10 -> "opening"
                turns < 35 -> "middle"
                else -> "endgame"
            }
            val isDouble = dice.distinct().size == 1
            val isSecondPlayersFirstTurn =
                secondPlayerFirstTurnPending && side == openingSide.opponent()
            val allowTwoFromHead = isSecondPlayersFirstTurn &&
                isDouble && dice[0] in setOf(3, 4, 6)
            if (isSecondPlayersFirstTurn) secondPlayerFirstTurnPending = false

            if (turns >= captureFromTurn &&
                turns % sampleEveryTurns == 0 &&
                (phaseCounts[phase] ?: 0) < maxSamplesPerPhase
            ) {
                captured += CapturedPosition(
                    position, side, turns, phase, dice.toList(), 0, allowTwoFromHead
                )
                phaseCounts[phase] = (phaseCounts[phase] ?: 0) + 1
            }

            var paths = Rules.legalMovePaths(position, side, dice, 0, allowTwoFromHead)
            val remainingDice = dice.toMutableList()
            var headMoves = 0
            var moveGuard = 0

            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && moveGuard++ < 4) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break

                val level = if (side == Side.WHITE) whiteLevel else blackLevel
                val chosen = Bot.chooseMove(
                    position = position,
                    side = side,
                    moves = legalFirstMoves,
                    dice = remainingDice,
                    headMoves = headMoves,
                    difficulty = level,
                    allowTwoFromHead = allowTwoFromHead
                )
                val matching = paths.filter { it.firstOrNull() == chosen }
                if (matching.isEmpty()) break

                position = Rules.apply(position, side, chosen)
                paths = matching.map { it.drop(1) }
                remainingDice.remove(chosen.die)
                if (chosen.from == side.head) headMoves++

                if (position.off(side) >= 15) {
                    Bot.resetOpponentStyle()
                    return GameResult(side, captured)
                }
            }

            turns++
            side = side.opponent()
            val a = random.nextInt(1, 7)
            val b = random.nextInt(1, 7)
            dice = if (a == b) listOf(a, a, a, a) else listOf(a, b)
        }

        Bot.resetOpponentStyle()
        return null
    }
}
