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
        val selfPlayPositions: Int,
        val outputMin: Double,
        val outputMax: Double,
        val outputMean: Double,
        val diagnostics: String,
        val modelSnapshot: String,
        val latestSnapshot: String,
        val checkpoints: Map<Int, String>,
        val whitePositiveRate: Double,
        val blackPositiveRate: Double,
        val averageTurns: Double,
        val learningRateMin: Double,
        val learningRateMax: Double,
        val learningRateUpdates: Long,
        val inputFeatures: Int,
        val initializedFromOrion: Boolean,
        val initializationDiagnostic: String,
        val zBalanceValid: Boolean
    )

    internal fun continuationLearningRate(
        base: Double,
        step: Long,
        totalSteps: Long,
        warmupFraction: Double = 0.05,
        minimumRatio: Double = 0.10
    ): Double {
        require(base > 0.0 && base.isFinite())
        require(totalSteps > 0L && step >= 0L)
        require(warmupFraction in 0.0..0.5 && minimumRatio in 0.0..1.0)
        val warmupSteps = (totalSteps * warmupFraction).toLong().coerceIn(1L, maxOf(1L, totalSteps - 1L))
        if (step < warmupSteps) {
            val progress = (step + 1L).toDouble() / warmupSteps.toDouble()
            return base * (minimumRatio + (1.0 - minimumRatio) * progress)
        }
        val decaySteps = maxOf(1L, totalSteps - warmupSteps - 1L)
        val progress = ((step - warmupSteps).toDouble() / decaySteps.toDouble()).coerceIn(0.0, 1.0)
        val cosine = 0.5 * (1.0 + kotlin.math.cos(Math.PI * progress))
        return base * (minimumRatio + (1.0 - minimumRatio) * cosine)
    }

    internal fun terminalTarget(winner: Side, perspective: Side): Double =
        if (winner == perspective) 1.0 else 0.0

    /** Maps the next state's value into the current state's player perspective before TD(lambda). */
    internal fun tdLambdaTarget(
        currentSide: Side,
        nextSide: Side,
        nextProbability: Double,
        futureReturn: Double,
        lambda: Double
    ): Double {
        require(nextProbability in 0.0..1.0 && futureReturn in 0.0..1.0)
        require(lambda in 0.0..1.0)
        val samePerspective = nextSide == currentSide
        val bootstrap = if (samePerspective) nextProbability else 1.0 - nextProbability
        val continuation = if (samePerspective) futureReturn else 1.0 - futureReturn
        return (1.0 - lambda) * bootstrap + lambda * continuation
    }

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
        lambda: Double = 0.7,
        searchDepth: Int = 1,
        checkpointEveryGames: Int = 500,
        useStrategicFeatures: Boolean = false,
        onCheckpoint: ((Int, String) -> Unit)? = null
    ): Report {
        require(selfPlayGames > 0 && maxTurnsPerGame > 0)
        require(epsilonStart in 0.0..1.0 && epsilonEnd in 0.0..1.0)
        require(lambda in 0.0..1.0)
        require(searchDepth >= 1)
        require(checkpointEveryGames > 0)

        val random = Random(seed)
        var initializedFromOrion = false
        var initializationDiagnostic = "Seeded random initialization"
        val loadedModel = initialSnapshot?.let { snapshot ->
            if (snapshot.startsWith("COSMOS_NARDE_MLP_NARDEAI_V1")) {
                val initialization = NeuralValueNetworkV2.fromOrionSnapshotOrRandom(snapshot, seed)
                initializedFromOrion = initialization.importedOrion
                initializationDiagnostic = initialization.diagnostic
                initialization.model
            } else {
                initializationDiagnostic = "Resumed native V2 checkpoint"
                NeuralValueNetworkV2.deserialize(snapshot)
            }
        }
        val model = when {
            loadedModel != null && useStrategicFeatures -> {
                initializationDiagnostic += "; upgraded with 12 strategic inputs"
                loadedModel.withStrategicFeatures()
            }
            loadedModel != null -> loadedModel
            useStrategicFeatures -> NeuralValueNetworkV2.createStrategic(seed)
            else -> NeuralValueNetworkV2.create(seed)
        }
        val baseRate = 0.0005
        val estimatedSteps = selfPlayGames.toLong() * 32L
        // The serialized optimizer step is cumulative. A continuation must schedule
        // against its own local step counter, not divide the old global step by a
        // newly extended total (which collapses the LR almost to zero).
        model.setScheduleTotalSteps(model.optimizerUpdates + estimatedSteps)
        var scheduleStep = 0L
        var learningRateMin = Double.POSITIVE_INFINITY
        var learningRateMax = 0.0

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
            val rate = continuationLearningRate(baseRate, scheduleStep, estimatedSteps)
            learningRateMin = minOf(learningRateMin, rate)
            learningRateMax = maxOf(learningRateMax, rate)
            val stats = model.trainFeatures(sample.features, sample.target, rate)
            lossSum += stats.loss
            updates++
            scheduleStep++
        }

        for (gameIndex in 0 until selfPlayGames) {
            val progress = if (selfPlayGames <= 1) 1.0
                else gameIndex.toDouble() / (selfPlayGames - 1).toDouble()
            val epsilon = epsilonStart + (epsilonEnd - epsilonStart) * progress
            val result = playSelfPlayGame(
                evaluator = model,
                random = Random(seed.toLong() + 700001L * (gameIndex + 1)),
                maxTurns = maxTurnsPerGame,
                epsilon = epsilon,
                searchDepth = searchDepth
            ) ?: continue

            completed++
            totalTurns += result.turns
            // Count terminal outcomes once per completed game, not once per position.
            // Position-weighting biases color win rates by game length and turn count.
            whiteCount++
            blackCount++
            if (result.winner == Side.WHITE) whitePositive++ else blackPositive++
            val fresh = ArrayList<Sample>(result.samples.size)
            var futureReturn = 0.0
            for (index in result.samples.indices.reversed()) {
                val current = result.samples[index]
                val target = if (index == result.samples.lastIndex) {
                    terminalTarget(result.winner, current.side)
                } else {
                    val next = result.samples[index + 1]
                    val nextProbability = model.probability(next.position, next.side)
                    tdLambdaTarget(
                        currentSide = current.side,
                        nextSide = next.side,
                        nextProbability = nextProbability,
                        futureReturn = futureReturn,
                        lambda = lambda
                    )
                }
                futureReturn = target
                val sample = Sample(model.encode(current.position, current.side), target)
                fresh += sample
                replay.addLast(sample)
                if (replay.size > 50000) replay.removeFirst()
                // Terminal color win-rate counters are updated once per game above.
            }
            positionCount += fresh.size

            // Train only on completed self-play trajectories, sampled from replay.
            if (replay.isNotEmpty()) {
                val replaySnapshot = replay.toList()
                repeat(32) {
                    update(replaySnapshot[random.nextInt(replaySnapshot.size)])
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

            if ((gameIndex + 1) % checkpointEveryGames == 0) {
                val snapshot = model.serialize()
                checkpoints[gameIndex + 1] = snapshot
                onCheckpoint?.invoke(gameIndex + 1, snapshot)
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
        val finalWhiteRate = if (whiteCount == 0) 0.0 else whitePositive.toDouble() / whiteCount
        val finalBlackRate = if (blackCount == 0) 0.0 else blackPositive.toDouble() / blackCount
        val zBalanceValid = whiteCount > 0 && blackCount > 0 &&
            finalWhiteRate in 0.45..0.55 && finalBlackRate in 0.45..0.55

        return Report(
            requestedSelfPlayGames = selfPlayGames,
            completedSelfPlayGames = completed,
            selfPlayPositions = positionCount,
            outputMin = outputMin,
            outputMax = outputMax,
            outputMean = if (outputCount == 0) 0.0 else outputSum / outputCount,
            diagnostics = diagnostics.toString(),
            modelSnapshot = finalSnapshot,
            latestSnapshot = finalSnapshot,
            checkpoints = checkpoints,
            whitePositiveRate = finalWhiteRate,
            blackPositiveRate = finalBlackRate,
            averageTurns = totalTurns.toDouble() / completed,
            learningRateMin = if (learningRateMin.isFinite()) learningRateMin else 0.0,
            learningRateMax = learningRateMax,
            learningRateUpdates = scheduleStep,
            inputFeatures = model.inputFeatureCount,
            initializedFromOrion = initializedFromOrion,
            initializationDiagnostic = initializationDiagnostic,
            zBalanceValid = zBalanceValid
        )
    }


    /**
     * Experimental path: preserves the V5 core and trains only the appended strategic inputs.
     * Frozen-teacher data generation: V5 plays both colors and is never updated.
     * TD(lambda) targets use frozen V5 bootstrap values; only appended strategic
     * input columns are optimized in the 206-input candidate.
     */
    fun trainStrategicOnlyFromFrozenV5(
        selfPlayGames: Int,
        seed: Int,
        maxTurnsPerGame: Int = 700,
        initialSnapshot: String,
        lambda: Double = 0.7,
        searchDepth: Int = 2,
        checkpointEveryGames: Int = 250,
        onCheckpoint: ((Int, String) -> Unit)? = null
    ): Report {
        require(selfPlayGames > 0 && maxTurnsPerGame > 0 && lambda in 0.0..1.0)
        require(searchDepth >= 1)
        require(checkpointEveryGames > 0)
        val frozenV5 = NeuralValueNetworkV2.deserialize(initialSnapshot)
        require(frozenV5.inputFeatureCount == NeuralValueNetworkV2.INPUTS)
        val model = frozenV5.withStrategicFeatures()
        val random = Random(seed)
        val replay = ArrayDeque<Sample>()
        val checkpoints = linkedMapOf<Int, String>()
        val diagnostics = StringBuilder()
        var completed = 0
        var positionCount = 0
        var totalTurns = 0
        var whiteWins = 0
        var blackWins = 0
        var updates = 0L
        var lossSum = 0.0
        var lrMin = Double.POSITIVE_INFINITY
        var lrMax = 0.0
        val estimatedSteps = selfPlayGames.toLong() * 32L
        var scheduleStep = 0L
        val baseRate = 0.0005

        for (gameIndex in 0 until selfPlayGames) {
            val result = playSelfPlayGame(
                evaluator = frozenV5,
                random = Random(seed.toLong() + 700001L * (gameIndex + 1)),
                maxTurns = maxTurnsPerGame,
                epsilon = 0.02,
                searchDepth = searchDepth
            ) ?: continue
            completed++
            totalTurns += result.turns
            if (result.winner == Side.WHITE) whiteWins++ else blackWins++
            val fresh = ArrayList<Sample>(result.samples.size)
            var futureReturn = 0.0
            for (index in result.samples.indices.reversed()) {
                val current = result.samples[index]
                val target = if (index == result.samples.lastIndex) {
                    terminalTarget(result.winner, current.side)
                } else {
                    val next = result.samples[index + 1]
                    tdLambdaTarget(
                        currentSide = current.side,
                        nextSide = next.side,
                        nextProbability = frozenV5.probability(next.position, next.side),
                        futureReturn = futureReturn,
                        lambda = lambda
                    )
                }
                futureReturn = target
                val sample = Sample(model.encode(current.position, current.side), target)
                fresh += sample
                replay.addLast(sample)
                if (replay.size > 50000) replay.removeFirst()
            }
            positionCount += fresh.size
            val snapshot = replay.toList()
            repeat(32) {
                if (snapshot.isNotEmpty()) {
                    val rate = continuationLearningRate(baseRate, scheduleStep, estimatedSteps)
                    lrMin = minOf(lrMin, rate)
                    lrMax = maxOf(lrMax, rate)
                    val selected = snapshot[random.nextInt(snapshot.size)]
                    val stats = model.trainStrategicFeaturesOnly(
                        selected.features,
                        selected.target,
                        rate
                    )
                    lossSum += stats.loss
                    updates++
                    scheduleStep++
                }
            }
            if ((gameIndex + 1) % 50 == 0 || gameIndex == selfPlayGames - 1) {
                diagnostics.appendLine(
                    "game=${gameIndex + 1}, completed=$completed, positions=$positionCount" +
                        ", avgTurns=${if (completed == 0) 0.0 else totalTurns.toDouble() / completed}" +
                        ", avgLoss=${if (updates == 0L) 0.0 else lossSum / updates}" +
                        ", strategicUpdates=$updates, replay=${replay.size}"
                )
                lossSum = 0.0
            }
            if ((gameIndex + 1) % checkpointEveryGames == 0) {
                val snapshotText = model.serialize()
                checkpoints[gameIndex + 1] = snapshotText
                onCheckpoint?.invoke(gameIndex + 1, snapshotText)
            }
        }
        require(completed == selfPlayGames) { "Only $completed/$selfPlayGames frozen V5 games completed" }
        val finalSnapshot = model.serialize()
        if (selfPlayGames !in checkpoints) checkpoints[selfPlayGames] = finalSnapshot
        require(model.frozenCoreMatches(frozenV5)) { "Frozen V5 core changed during strategic-only training" }
        return Report(
            requestedSelfPlayGames = selfPlayGames,
            completedSelfPlayGames = completed,
            selfPlayPositions = positionCount,
            outputMin = 0.0,
            outputMax = 1.0,
            outputMean = 0.0,
            diagnostics = diagnostics.toString(),
            modelSnapshot = finalSnapshot,
            latestSnapshot = finalSnapshot,
            checkpoints = checkpoints,
            whitePositiveRate = whiteWins.toDouble() / completed,
            blackPositiveRate = blackWins.toDouble() / completed,
            averageTurns = totalTurns.toDouble() / completed,
            learningRateMin = if (lrMin.isFinite()) lrMin else 0.0,
            learningRateMax = lrMax,
            learningRateUpdates = scheduleStep,
            inputFeatures = model.inputFeatureCount,
            initializedFromOrion = false,
            initializationDiagnostic = "Frozen V5 generated all trajectories; only 12 strategic input columns updated",
            zBalanceValid = whiteWins.toDouble() / completed in 0.45..0.55 &&
                blackWins.toDouble() / completed in 0.45..0.55
        )
    }

    private fun playSelfPlayGame(
        evaluator: NeuralValueNetworkV2,
        random: Random,
        maxTurns: Int,
        epsilon: Double,
        searchDepth: Int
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
                val activePaths = paths.filter { it.isNotEmpty() }
                val legalFirstMoves = activePaths.map { it.first() }.distinct()
                if (legalFirstMoves.isEmpty()) break
                val chosen = if (random.nextDouble() < epsilon) {
                    activePaths[random.nextInt(activePaths.size)].first()
                } else {
                    NeuralExpectiminimax.chooseMove(
                        position = position,
                        side = side,
                        dice = remainingDice,
                        headMoves = headMoves,
                        allowTwoFromHead = allowTwoFromHead,
                        legalFirstMoves = legalFirstMoves,
                        evaluator = evaluator,
                        depth = searchDepth
                    )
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
