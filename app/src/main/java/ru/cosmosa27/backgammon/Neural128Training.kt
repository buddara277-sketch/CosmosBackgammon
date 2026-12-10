package ru.cosmosa27.backgammon

import java.util.ArrayDeque
import kotlin.random.Random

/**
 * Single-network, both-sides self-play with terminal-outcome TD(lambda).
 * No search-teacher data or teacher refresh is used in this training cycle.
 */
internal object Neural128Training {
    internal data class Report(
        val requestedSelfPlayGames: Int,
        val completedSelfPlayGames: Int,
        val teacherPositions: Int,
        val validationPositions: Int,
        val selfPlayPositions: Int,
        val baselineBrier: Double,
        val bestValidationBrier: Double,
        val finalValidationBrier: Double,
        val moveAgreement: Double,
        val outputMin: Double,
        val outputMax: Double,
        val outputMean: Double,
        val diagnostics: String,
        val modelSnapshot: String,
        val latestSnapshot: String,
        val checkpoints: Map<Int, String>,
        val whitePositiveRate: Double,
        val blackPositiveRate: Double,
        val averageTurns: Double
    )

    private data class PositionSample(val position: Position, val side: Side)
    private data class Sample(val features: FloatArray, val target: Double)
    private data class GameResult(
        val winner: Side,
        val samples: List<PositionSample>,
        val turns: Int
    )

    fun train(
        selfPlayGames: Int = 500,
        seed: Int = 42,
        maxTurnsPerGame: Int = 700,
        initialSnapshot: String? = null,
        epsilonStart: Double = 0.10,
        epsilonEnd: Double = 0.02,
        lambda: Double = 0.7
    ): Report {
        require(selfPlayGames > 0 && maxTurnsPerGame > 0)
        require(epsilonStart in 0.0..1.0 && epsilonEnd in 0.0..1.0)
        require(lambda in 0.0..1.0)

        val random = Random(seed)
        val model = initialSnapshot?.let(NeuralValueNetworkV2::deserialize)
            ?: NeuralValueNetworkV2.create(seed)
        val baseRate = 0.0005
        val estimatedSteps = selfPlayGames.toLong() * 32L
        if (model.scheduledUpdates <= model.optimizerUpdates) {
            model.setScheduleTotalSteps(model.optimizerUpdates + estimatedSteps)
        }

        val replay = ArrayDeque<Sample>()
        val checkpoints = linkedMapOf<Int, String>()
        val diagnostics = StringBuilder()
        var completed = 0
        var positionCount = 0
        var totalTurns = 0
        var whitePositive = 0
        var whiteCount = 0
        var blackPositive = 0
        var blackCount = 0
        var lossSum = 0.0
        var updates = 0L
        var outputMin = 1.0
        var outputMax = 0.0
        var outputSum = 0.0
        var outputCount = 0

        fun update(sample: Sample) {
            val rate = NeuralValueNetworkV2.cosineLearningRate(
                baseRate, model.optimizerUpdates, model.scheduledUpdates
            ).coerceAtLeast(0.000001)
            val stats = model.trainFeatures(sample.features, sample.target, rate)
            lossSum += stats.loss
            updates++
        }

        for (gameIndex in 0 until selfPlayGames) {
            val progress = if (selfPlayGames <= 1) 1.0
                else gameIndex.toDouble() / (selfPlayGames - 1).toDouble()
            val epsilon = epsilonStart + (epsilonEnd - epsilonStart) * progress
            val result = playSelfPlayGame(
                evaluator = model,
                random = Random(seed.toLong() + 700001L * (gameIndex + 1)),
                maxTurns = maxTurnsPerGame,
                epsilon = epsilon
            ) ?: continue

            completed++
            totalTurns += result.turns
            val fresh = ArrayList<Sample>(result.samples.size)
            var futureReturn = 0.0
            for (index in result.samples.indices.reversed()) {
                val current = result.samples[index]
                val target = if (index == result.samples.lastIndex) {
                    if (result.winner == current.side) 1.0 else 0.0
                } else {
                    val next = result.samples[index + 1]
                    val nextReturnInCurrentPerspective =
                        if (next.side == current.side) futureReturn else 1.0 - futureReturn
                    val nextProbability = model.probability(next.position, next.side)
                    val bootstrapInCurrentPerspective =
                        if (next.side == current.side) nextProbability else 1.0 - nextProbability
                    (1.0 - lambda) * bootstrapInCurrentPerspective +
                        lambda * nextReturnInCurrentPerspective
                }
                futureReturn = target
                val sample = Sample(model.encode(current.position, current.side), target)
                fresh += sample
                replay.addLast(sample)
                if (replay.size > 50000) replay.removeFirst()
                if (current.side == Side.WHITE) {
                    whiteCount++
                    if (target >= 0.5) whitePositive++
                } else {
                    blackCount++
                    if (target >= 0.5) blackPositive++
                }
            }
            positionCount += fresh.size

            // Train only on completed self-play trajectories, sampled from replay.
            if (replay.isNotEmpty()) {
                repeat(32) {
                    val selected = replay.elementAt(random.nextInt(replay.size))
                    update(selected)
                }
            }

            if ((gameIndex + 1) % 50 == 0 || gameIndex == selfPlayGames - 1) {
                val averageLoss = if (updates == 0L) 0.0 else lossSum / updates
                val whiteRate = if (whiteCount == 0) 0.0 else whitePositive.toDouble() / whiteCount
                val blackRate = if (blackCount == 0) 0.0 else blackPositive.toDouble() / blackCount
                diagnostics.appendLine(
                    "game=${gameIndex + 1}, completed=$completed, positions=$positionCount" +
                        ", avgTurns=${if (completed == 0) 0.0 else totalTurns.toDouble() / completed}" +
                        ", epsilon=$epsilon, loss=$averageLoss" +
                        ", zPositiveWhite=$whiteRate, zPositiveBlack=$blackRate" +
                        ", replay=${replay.size}, updates=$updates"
                )
                lossSum = 0.0
                updates = 0L
            }

            if ((gameIndex + 1) % 100 == 0) {
                val snapshot = model.serialize()
                checkpoints[gameIndex + 1] = snapshot
            }
        }

        val finalSnapshot = model.serialize()
        if (selfPlayGames !in checkpoints) checkpoints[selfPlayGames] = finalSnapshot
        // Output telemetry is measured on the final position distribution retained in replay.
        for (sample in replay) {
            val p = model.probabilityFeatures(sample.features)
            outputMin = minOf(outputMin, p)
            outputMax = maxOf(outputMax, p)
            outputSum += p
            outputCount++
        }
        require(completed > 0) { "No self-play games completed; increase maxTurnsPerGame" }

        return Report(
            requestedSelfPlayGames = selfPlayGames,
            completedSelfPlayGames = completed,
            teacherPositions = 0,
            validationPositions = 0,
            selfPlayPositions = positionCount,
            baselineBrier = 0.0,
            bestValidationBrier = 0.0,
            finalValidationBrier = 0.0,
            moveAgreement = 0.0,
            outputMin = outputMin,
            outputMax = outputMax,
            outputMean = if (outputCount == 0) 0.0 else outputSum / outputCount,
            diagnostics = diagnostics.toString(),
            modelSnapshot = finalSnapshot,
            latestSnapshot = finalSnapshot,
            checkpoints = checkpoints,
            whitePositiveRate = if (whiteCount == 0) 0.0 else whitePositive.toDouble() / whiteCount,
            blackPositiveRate = if (blackCount == 0) 0.0 else blackPositive.toDouble() / blackCount,
            averageTurns = totalTurns.toDouble() / completed
        )
    }

    private fun playSelfPlayGame(
        evaluator: NeuralValueNetworkV2,
        random: Random,
        maxTurns: Int,
        epsilon: Double
    ): GameResult? {
        var position = Position.initial()
        var dieA = random.nextInt(1, 7)
        var dieB = random.nextInt(1, 7)
        while (dieA == dieB) {
            dieA = random.nextInt(1, 7)
            dieB = random.nextInt(1, 7)
        }
        val openingSide = if (dieA > dieB) Side.WHITE else Side.BLACK
        var side = openingSide
        var secondPlayerFirstTurnPending = true
        var dice = listOf(dieA, dieB)
        var turns = 0
        val samples = mutableListOf<PositionSample>()

        while (turns < maxTurns) {
            samples += PositionSample(position, side)
            val isDouble = dice.distinct().size == 1
            val isSecondFirst = secondPlayerFirstTurnPending && side == openingSide.opponent()
            val allowTwoFromHead = isSecondFirst && isDouble && dice[0] in setOf(3, 4, 6)
            if (isSecondFirst) secondPlayerFirstTurnPending = false

            var paths = Rules.legalMovePaths(position, side, dice, 0, allowTwoFromHead)
            var remainingDice = dice.toMutableList()
            var headMoves = 0
            var guard = 0
            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && guard++ < 4) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break
                val chosen = if (random.nextDouble() < epsilon) {
                    legalFirstMoves[random.nextInt(legalFirstMoves.size)]
                } else {
                    legalFirstMoves.maxByOrNull { move ->
                        val next = Rules.apply(position, side, move)
                        if (next.off(side) >= 15) 1.0 else evaluator.probability(next, side)
                    } ?: legalFirstMoves.first()
                }
                val matching = paths.filter { it.firstOrNull() == chosen }
                if (matching.isEmpty()) break
                position = Rules.apply(position, side, chosen)
                paths = matching.map { it.drop(1) }
                remainingDice.remove(chosen.die)
                if (chosen.from == side.head) headMoves++
                if (position.off(side) >= 15) return GameResult(side, samples, turns + 1)
            }

            turns++
            side = side.opponent()
            val a = random.nextInt(1, 7)
            val b = random.nextInt(1, 7)
            dice = if (a == b) listOf(a, a, a, a) else listOf(a, b)
        }
        return null
    }
}
