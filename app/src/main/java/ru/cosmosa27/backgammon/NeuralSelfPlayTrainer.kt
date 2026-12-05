package ru.cosmosa27.backgammon

import kotlin.math.PI
import kotlin.math.cos
import kotlin.random.Random

/**
 * Hybrid training:
 * 1) positions from completed games are labelled by the bounded expert search (teacher);
 * 2) the same replay buffer also receives terminal-outcome samples from the neural seat;
 * 3) mini-batch epochs use a cosine learning-rate schedule.
 *
 * The old V1 checkpoint is migrated by NeuralPositionEvaluator.deserialize and retained
 * separately by the workflow as the immutable baseline artifact.
 */
internal object NeuralSelfPlayTrainer {
    internal data class Report(
        val requestedGames: Int,
        val completedGames: Int,
        val positions: Int,
        val whiteWins: Int,
        val blackWins: Int,
        val averageTurns: Double,
        val meanHuberTrainingLoss: Double,
        val modelSnapshot: String,
        val initializedFromCheckpoint: Boolean,
        val teacherPositions: Int,
        val replayBufferPositions: Int,
        val validationPositions: Int,
        val validationMseBefore: Double,
        val validationMseAfter: Double,
        val bestMoveAgreementBefore: Double,
        val bestMoveAgreementAfter: Double,
        val legacyControlMse: Double,
        val legacyControlAgreement: Double
    )

    private data class PositionSample(val features: FloatArray, val target: Double, val endgame: Boolean)
    private data class TeacherCandidate(val position: Position, val perspective: Side, val sideToMove: Side, val endgame: Boolean)
    private data class ValidationSample(
        val candidate: TeacherCandidate,
        val features: FloatArray,
        val target: Double,
        val dice: List<Int>,
        val teacherMove: Move?
    )

    fun train(
        games: Int,
        seed: Int,
        epochs: Int = 5,
        maxTurnsPerGame: Int = 700,
        hidden: Int = 128,
        learningRate: Double = 0.00035,
        initialModelSnapshot: String? = null,
        teacherLimit: Int = 3000,
        teacherBudgetMillis: Long = 18L
    ): Report {
        require(games > 0 && epochs > 0 && maxTurnsPerGame > 0)
        require(hidden in 1..512 && learningRate > 0.0 && teacherLimit > 0)
        val random = Random(seed)
        val evaluator = initialModelSnapshot?.let { NeuralPositionEvaluator.deserialize(it) }
            ?: NeuralPositionEvaluator(hidden = hidden, seed = seed)
        val replay = mutableListOf<PositionSample>()
        val teacherCandidates = mutableListOf<TeacherCandidate>()
        var teacherCandidatesSeen = 0
        val teacherRandom = Random(seed xor 0xC0FFEE)
        fun retainTeacherCandidate(candidate: TeacherCandidate) {
            teacherCandidatesSeen++
            if (teacherCandidates.size < teacherLimit * 2) {
                teacherCandidates += candidate
            } else {
                val slot = teacherRandom.nextInt(teacherCandidatesSeen)
                if (slot < teacherLimit * 2) teacherCandidates[slot] = candidate
            }
        }
        var completed = 0
        var whiteWins = 0
        var blackWins = 0
        var totalTurns = 0

        repeat(games) { gameIndex ->
            val neuralSide = if (gameIndex % 2 == 0) Side.WHITE else Side.BLACK
            val gameSamples = mutableListOf<Pair<FloatArray, Side>>()
            val result = playOneGame(
                random = random,
                maxTurns = maxTurnsPerGame,
                evaluator = evaluator,
                neuralSide = neuralSide,
                onTurn = { position, side, turn ->
                    // Train both evaluation perspectives for the same actual game state.
                    // sideToMove stays fixed; only the value perspective changes.
                    if (turn % 2 == 0) {
                        val endgame = position.off(Side.WHITE) + position.off(Side.BLACK) >= 8
                        retainTeacherCandidate(TeacherCandidate(position, side, side, endgame))
                        retainTeacherCandidate(TeacherCandidate(position, side.opponent(), side, endgame))
                    }
                    if (side == neuralSide) {
                        gameSamples += NeuralPositionEvaluator.encode(position, side) to side
                    }
                }
            ) ?: return@repeat

            completed++
            totalTurns += result.turns
            if (result.winner == Side.WHITE) whiteWins++ else blackWins++
            val outcomeSamples = gameSamples.map { (features, perspective) ->
                PositionSample(features, if (perspective == result.winner) 0.90 else -0.90, false)
            }
            replay.addAll(outcomeSamples)
            if (replay.size > 200_000) replay.subList(0, replay.size - 200_000).clear()
        }

        // Endgame-first curriculum: prioritize positions with many checkers already borne off,
        // then mix in contact/race positions from earlier phases.
        val selected = teacherCandidates.sortedByDescending { it.endgame }.take(teacherLimit)
        val validationIndices = selected.indices.filter { it % 10 == 0 || it % 10 == 1 }.take(200).toSet()
        val validationRandom = Random(seed xor 0x51A7)
        val validation = mutableListOf<ValidationSample>()
        for ((index, candidate) in selected.withIndex()) {
            val target = ExpertSearch.teacherValue(
                position = candidate.position,
                perspective = candidate.perspective,
                sideToMove = candidate.sideToMove,
                budgetMillis = teacherBudgetMillis
            ).coerceIn(-0.90, 0.90)
            if (index in validationIndices) {
                val a = validationRandom.nextInt(1, 7)
                val b = validationRandom.nextInt(1, 7)
                val dice = if (a == b) listOf(a, a, a, a) else listOf(a, b)
                val legal = Rules.legalMoves(candidate.position, candidate.sideToMove, dice, 0)
                val teacherMove = if (candidate.perspective == candidate.sideToMove && legal.isNotEmpty()) {
                    ExpertSearch.chooseMove(
                        candidate.position, candidate.sideToMove, dice, 0, false, legal
                    )
                } else null
                validation += ValidationSample(
                    candidate,
                    NeuralPositionEvaluator.encode(
                        candidate.position, candidate.perspective, candidate.sideToMove
                    ),
                    target,
                    dice,
                    teacherMove
                )
            } else {
                replay += PositionSample(
                    NeuralPositionEvaluator.encode(
                        candidate.position, candidate.perspective, candidate.sideToMove
                    ),
                    target,
                    candidate.endgame
                )
            }
        }
        require(replay.isNotEmpty()) { "No training positions were generated" }
        val validationMseBefore = validationMse(evaluator, validation)
        val agreementBefore = bestMoveAgreement(evaluator, validation)
        val legacyControl = initialModelSnapshot?.let {
            NeuralPositionEvaluator.deserialize(it, preserveLegacyBehavior = true)
        }
        val legacyControlMse = legacyControl?.let { validationMse(it, validation) } ?: validationMseBefore
        val legacyControlAgreement = legacyControl?.let { bestMoveAgreement(it, validation) } ?: agreementBefore

        // Shuffle into a replay buffer; mini-batches prevent the network from seeing only
        // one consecutive phase of one game. Endgame targets enter first (curriculum),
        // while every epoch mixes them with earlier positions.
        var errorSum = 0.0
        var errorCount = 0
        var bestValidationMse = validationMseBefore
        var bestSnapshot = evaluator.serialize()
        var staleEpochs = 0
        val batchSize = 64
        for (epoch in 0 until epochs) {
            val rate = learningRate * 0.5 * (1.0 + cos(PI * epoch / maxOf(1, epochs - 1)))
            val eligible = if (epoch == 0) replay.indices.filter { replay[it].endgame }
                .ifEmpty { replay.indices.toList() }
                else replay.indices.toList()
            val order = eligible.shuffled(random)
            for (batchStart in order.indices step batchSize) {
                val end = minOf(batchStart + batchSize, order.size)
                val batch = (batchStart until end).map { offset ->
                    val sample = replay[order[offset]]
                    sample.features to sample.target
                }
                errorSum += evaluator.trainBatch(batch, rate) * batch.size
                errorCount += batch.size
            }

            val epochValidationMse = validationMse(evaluator, validation)
            if (epochValidationMse < bestValidationMse) {
                bestValidationMse = epochValidationMse
                bestSnapshot = evaluator.serialize()
                staleEpochs = 0
            } else {
                staleEpochs++
                if (staleEpochs >= 2) break
            }
        }

        val bestEvaluator = NeuralPositionEvaluator.deserialize(bestSnapshot)
        val validationMseAfter = validationMse(bestEvaluator, validation)
        val agreementAfter = bestMoveAgreement(bestEvaluator, validation)

        return Report(
            requestedGames = games,
            completedGames = completed,
            positions = replay.size,
            whiteWins = whiteWins,
            blackWins = blackWins,
            averageTurns = if (completed == 0) 0.0 else totalTurns.toDouble() / completed,
            meanHuberTrainingLoss = if (errorCount == 0) 0.0 else errorSum / errorCount,
            modelSnapshot = bestSnapshot,
            initializedFromCheckpoint = initialModelSnapshot != null,
            teacherPositions = selected.size,
            replayBufferPositions = replay.size,
            validationPositions = validation.size,
            validationMseBefore = validationMseBefore,
            validationMseAfter = validationMseAfter,
            bestMoveAgreementBefore = agreementBefore,
            bestMoveAgreementAfter = agreementAfter,
            legacyControlMse = legacyControlMse,
            legacyControlAgreement = legacyControlAgreement
        )
    }


    private fun validationMse(
        evaluator: NeuralPositionEvaluator,
        samples: List<ValidationSample>
    ): Double = if (samples.isEmpty()) 0.0 else samples.map { sample ->
        val error = evaluator.valueFeatures(sample.features) - sample.target
        error * error
    }.average()

    private fun bestMoveAgreement(
        evaluator: NeuralPositionEvaluator,
        samples: List<ValidationSample>
    ): Double {
        if (samples.isEmpty()) return 0.0
        var matches = 0
        var compared = 0
        for (sample in samples) {
            val candidate = sample.candidate
            val teacherMove = sample.teacherMove ?: continue
            val legal = Rules.legalMoves(candidate.position, candidate.sideToMove, sample.dice, 0)
            if (legal.isEmpty()) continue
            val predicted = NeuralExpectiminimax.chooseMove(
                position = candidate.position,
                side = candidate.sideToMove,
                dice = sample.dice,
                headMoves = 0,
                allowTwoFromHead = false,
                legalFirstMoves = legal,
                evaluator = evaluator,
                depth = 1,
                evaluationPerspective = candidate.perspective
            )
            if (predicted == teacherMove) matches++
            compared++
        }
        return if (compared == 0) 0.0 else matches.toDouble() / compared
    }

    private data class GameResult(val winner: Side, val turns: Int)

    private fun playOneGame(
        random: Random,
        maxTurns: Int,
        evaluator: NeuralPositionEvaluator,
        neuralSide: Side,
        onTurn: (Position, Side, Int) -> Unit
    ): GameResult? {
        Bot.resetOpponentStyle()
        var position = Position.initial()
        var openingA = random.nextInt(1, 7)
        var openingB = random.nextInt(1, 7)
        while (openingA == openingB) {
            openingA = random.nextInt(1, 7)
            openingB = random.nextInt(1, 7)
        }
        var side = if (openingA > openingB) Side.WHITE else Side.BLACK
        val openingSide = side
        var secondPlayerFirstTurnPending = true
        var dice = listOf(openingA, openingB)
        var turns = 0

        while (turns < maxTurns) {
            onTurn(position, side, turns)
            val isDouble = dice.distinct().size == 1
            val isSecondPlayersFirstTurn = secondPlayerFirstTurnPending && side == openingSide.opponent()
            val allowTwoFromHead = isSecondPlayersFirstTurn && isDouble && dice[0] in setOf(3, 4, 6)
            if (isSecondPlayersFirstTurn) secondPlayerFirstTurnPending = false

            var headMoves = 0
            var paths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            val remainingDice = dice.toMutableList()
            var moveGuard = 0
            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && moveGuard++ < 4) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break
                val chosen = if (side == neuralSide) {
                    NeuralExpectiminimax.chooseMove(
                        position, side, remainingDice, headMoves, allowTwoFromHead,
                        legalFirstMoves, evaluator, depth = 1
                    )
                } else {
                    Bot.chooseMove(
                        position, side, legalFirstMoves, remainingDice, headMoves,
                        difficulty = 5, allowTwoFromHead = allowTwoFromHead
                    )
                }
                val matching = paths.filter { it.firstOrNull() == chosen }
                if (matching.isEmpty()) break
                position = Rules.apply(position, side, chosen)
                paths = matching.map { it.drop(1) }
                remainingDice.remove(chosen.die)
                if (chosen.from == side.head) headMoves++
                if (position.off(side) >= 15) {
                    Bot.resetOpponentStyle()
                    return GameResult(side, turns + 1)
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
