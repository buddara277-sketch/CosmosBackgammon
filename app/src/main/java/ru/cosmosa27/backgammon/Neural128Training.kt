package ru.cosmosa27.backgammon

import kotlin.math.sqrt
import kotlin.random.Random
import java.util.ArrayDeque

/**
 * Three-stage 128x128 training:
 * 1) supervised distillation from an independent two-ply long-narde search teacher;
 * 2) neural-vs-ExpertSearch self-play with TD(lambda) and persistent replay;
 * 3) periodic teacher re-scoring and fine-tuning.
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
        val latestSnapshot: String
    )

    private data class PositionSample(val position: Position, val side: Side, val turn: Int)
    private data class Sample(
        val features: FloatArray,
        val target: Double,
        val position: Position,
        val side: Side
    )
    private data class GameResult(val winner: Side, val samples: List<PositionSample>)

    fun train(
        selfPlayGames: Int = 600,
        teacherCount: Int = 400,
        validationCount: Int = 400,
        teacherEpochs: Int = 5,
        seed: Int = 20261207,
        maxTurnsPerGame: Int = 700,
        initialSnapshot: String? = null
    ): Report {
        require(selfPlayGames > 0 && teacherCount >= 30 && validationCount >= 30)
        require(teacherEpochs > 0 && maxTurnsPerGame > 0)

        val random = Random(seed)
        val model = initialSnapshot?.let(NeuralValueNetworkV2::deserialize)
            ?: NeuralValueNetworkV2.create(seed)
        val teacherPositions = buildPositions(teacherCount, seed + 101, maxTurnsPerGame)
        val validationPositions = buildPositions(validationCount, seed + 202, maxTurnsPerGame)
        val teacherSamples = teacherPositions.map { sample ->
            Sample(
                NeuralPositionEvaluator.encode(sample.position, sample.side),
                LongNardeSearchTeacher.probability(sample.position, sample.side, 2),
                sample.position,
                sample.side
            )
        }
        val validationSamples = validationPositions.map { sample ->
            Sample(
                NeuralPositionEvaluator.encode(sample.position, sample.side),
                LongNardeSearchTeacher.probability(sample.position, sample.side, 2),
                sample.position,
                sample.side
            )
        }

        val baseRate = 0.0005
        val estimatedSteps = teacherSamples.size.toLong() * teacherEpochs +
            selfPlayGames.toLong() * 32L + (selfPlayGames / 100).toLong() * 64L + 100L
        if (model.scheduledUpdates <= model.optimizerUpdates) {
            model.setScheduleTotalSteps(model.optimizerUpdates + estimatedSteps)
        }

        var updateCount = 0L
        var grad1 = 0.0
        var grad2 = 0.0
        var grad3 = 0.0
        var gradSamples = 0
        fun update(sample: Sample) {
            val lr = NeuralValueNetworkV2.cosineLearningRate(
                baseRate, model.optimizerUpdates, model.scheduledUpdates
            ).coerceAtLeast(0.000001)
            val stats = model.trainFeatures(sample.features, sample.target, lr)
            grad1 += stats.gradNorm1
            grad2 += stats.gradNorm2
            grad3 += stats.gradNorm3
            gradSamples++
            updateCount++
        }

        val baselineBrier = brier(model, validationSamples)
        var bestBrier = Double.POSITIVE_INFINITY
        var bestSnapshot = ""
        var bestAtGame = 0
        var previousCheckpoint = model.serialize()
        val diagnostics = StringBuilder()

        // Phase 1: supervised search-teacher distillation.
        repeat(teacherEpochs) {
            for (index in teacherSamples.indices.shuffled(random)) update(teacherSamples[index])
        }
        var metrics = validationMetrics(model, validationSamples)
        bestBrier = metrics.brier
        bestSnapshot = model.serialize()
        previousCheckpoint = bestSnapshot
        diagnostics.appendLine(
            "phase1 teacher: brier=" + metrics.brier +
                ", moveAgreement=" + metrics.moveAgreement +
                ", updates=" + updateCount
        )

        val replay = ArrayDeque<Sample>()
        var completed = 0
        var selfPlayPositionCount = 0
        for (gameIndex in 0 until selfPlayGames) {
            val neuralSide = if (gameIndex % 2 == 0) Side.WHITE else Side.BLACK
            val result = playSelfPlayGame(
                evaluator = model,
                neuralSide = neuralSide,
                random = Random(seed.toLong() + 700001L * (gameIndex + 1)),
                maxTurns = maxTurnsPerGame
            ) ?: continue

            completed++
            val terminal = if (result.winner == neuralSide) 1.0 else 0.0
            val fresh = mutableListOf<Sample>()
            var lambdaReturn = terminal
            for (index in result.samples.indices.reversed()) {
                val current = result.samples[index]
                if (index < result.samples.lastIndex) {
                    val nextFeatures = NeuralPositionEvaluator.encode(
                        result.samples[index + 1].position, neuralSide
                    )
                    val bootstrap = model.probabilityFeatures(nextFeatures)
                    lambdaReturn = 0.3 * bootstrap + 0.7 * lambdaReturn
                }
                val sample = Sample(
                    NeuralPositionEvaluator.encode(current.position, neuralSide),
                    lambdaReturn,
                    current.position,
                    neuralSide
                )
                fresh += sample
                replay.addLast(sample)
                if (replay.size > 50000) replay.removeFirst()
            }
            selfPlayPositionCount += fresh.size

            // 75% fresh/replay self-play, 25% teacher samples.
            repeat(32) { updateIndex ->
                val selected = if (updateIndex < 24 && fresh.isNotEmpty()) {
                    fresh[random.nextInt(fresh.size)]
                } else {
                    teacherSamples[random.nextInt(teacherSamples.size)]
                }
                update(selected)
            }

            // Phase 3: periodically re-label recent replay positions with the search teacher.
            if ((gameIndex + 1) % 100 == 0 && replay.isNotEmpty()) {
                val recent = replay.toList().takeLast(64)
                for (old in recent) {
                    val teacherTarget = LongNardeSearchTeacher.probability(old.position, old.side, 2)
                    update(old.copy(target = teacherTarget))
                }
            }

            if ((gameIndex + 1) % 50 == 0 || gameIndex == selfPlayGames - 1) {
                metrics = validationMetrics(model, validationSamples)
                val checkpoint = model.serialize()
                val delta = predictionDelta(previousCheckpoint, checkpoint, validationSamples)
                val n = gradSamples.coerceAtLeast(1)
                diagnostics.appendLine(
                    "game=" + (gameIndex + 1) +
                        ", completed=" + completed +
                        ", validationBrier=" + metrics.brier +
                        ", moveAgreement=" + metrics.moveAgreement +
                        ", outputRange=" + metrics.minimum + ".." + metrics.maximum +
                        ", outputMean=" + metrics.mean +
                        ", meanGradNorms=" + (grad1 / n) + "/" + (grad2 / n) + "/" + (grad3 / n) +
                        ", checkpointPredictionDelta=" + delta +
                        ", updates=" + updateCount
                )
                grad1 = 0.0; grad2 = 0.0; grad3 = 0.0; gradSamples = 0
                previousCheckpoint = checkpoint
                if (metrics.brier < bestBrier) {
                    bestBrier = metrics.brier
                    bestSnapshot = checkpoint
                    bestAtGame = gameIndex + 1
                }
            }
        }

        val finalMetrics = validationMetrics(model, validationSamples)
        diagnostics.appendLine("bestCheckpointGame=" + bestAtGame)
        diagnostics.appendLine("bestValidationBrier=" + bestBrier)
        diagnostics.appendLine("finalValidationBrier=" + finalMetrics.brier)

        return Report(
            requestedSelfPlayGames = selfPlayGames,
            completedSelfPlayGames = completed,
            teacherPositions = teacherSamples.size,
            validationPositions = validationSamples.size,
            selfPlayPositions = selfPlayPositionCount,
            baselineBrier = baselineBrier,
            bestValidationBrier = bestBrier,
            finalValidationBrier = finalMetrics.brier,
            moveAgreement = finalMetrics.moveAgreement,
            outputMin = finalMetrics.minimum,
            outputMax = finalMetrics.maximum,
            outputMean = finalMetrics.mean,
            diagnostics = diagnostics.toString(),
            modelSnapshot = bestSnapshot,
            latestSnapshot = model.serialize()
        )
    }

    private data class Metrics(
        val brier: Double,
        val moveAgreement: Double,
        val minimum: Double,
        val maximum: Double,
        val mean: Double
    )

    private fun brier(model: NeuralValueNetworkV2, samples: List<Sample>): Double {
        if (samples.isEmpty()) return 1.0
        var sum = 0.0
        for (sample in samples) {
            val error = model.probabilityFeatures(sample.features) - sample.target
            sum += error * error
        }
        return sum / samples.size
    }

    private fun validationMetrics(
        model: NeuralValueNetworkV2,
        samples: List<Sample>
    ): Metrics {
        var minimum = 1.0
        var maximum = 0.0
        var total = 0.0
        var brier = 0.0
        for (sample in samples) {
            val p = model.probabilityFeatures(sample.features)
            minimum = minOf(minimum, p)
            maximum = maxOf(maximum, p)
            total += p
            val error = p - sample.target
            brier += error * error
        }
        var agreements = 0
        var comparisons = 0
        for ((index, sample) in samples.withIndex()) {
            val diceA = index % 6 + 1
            val diceB = (index / 6) % 6 + 1
            val dice = if (diceA == diceB) listOf(diceA, diceA, diceA, diceA)
                else listOf(diceA, diceB)
            val paths = Rules.legalMovePaths(sample.position, sample.side, dice, 0, false)
                .filter { it.isNotEmpty() }
            if (paths.isEmpty()) continue
            val ranked = paths.map { path ->
                var next = sample.position
                for (move in path) next = Rules.apply(next, sample.side, move)
                path to next
            }.distinctBy { (_, next) -> listOf(next.points, next.whiteOff, next.blackOff) }
            val netChoice = ranked.maxByOrNull { (_, next) ->
                model.probability(next, sample.side)
            }?.first?.firstOrNull()
            val teacherChoice = ranked.maxByOrNull { (_, next) ->
                LongNardeSearchTeacher.probability(next, sample.side, 1)
            }?.first?.firstOrNull()
            if (netChoice != null && teacherChoice != null) {
                comparisons++
                if (netChoice == teacherChoice) agreements++
            }
        }
        return Metrics(
            brier = if (samples.isEmpty()) 1.0 else brier / samples.size,
            moveAgreement = if (comparisons == 0) 0.0 else agreements.toDouble() / comparisons,
            minimum = minimum,
            maximum = maximum,
            mean = if (samples.isEmpty()) 0.0 else total / samples.size
        )
    }

    private fun predictionDelta(
        previous: String,
        current: String,
        validation: List<Sample>
    ): Double {
        val oldModel = NeuralValueNetworkV2.deserialize(previous)
        val newModel = NeuralValueNetworkV2.deserialize(current)
        if (validation.isEmpty()) return 0.0
        return validation.sumOf {
            kotlin.math.abs(
                oldModel.probabilityFeatures(it.features) -
                    newModel.probabilityFeatures(it.features)
            )
        } / validation.size
    }

    private fun buildPositions(count: Int, seed: Int, maxTurns: Int): List<PositionSample> {
        val opening = mutableListOf<PositionSample>()
        val middle = mutableListOf<PositionSample>()
        val endgame = mutableListOf<PositionSample>()
        val quota = (count + 2) / 3
        val random = Random(seed)
        var game = 0
        while ((opening.size < quota || middle.size < quota || endgame.size < quota) && game < 10000) {
            Bot.resetOpponentStyle()
            var position = Position.initial()
            var a = random.nextInt(1, 7)
            var b = random.nextInt(1, 7)
            while (a == b) {
                a = random.nextInt(1, 7); b = random.nextInt(1, 7)
            }
            val openingSide = if (a > b) Side.WHITE else Side.BLACK
            var side = openingSide
            var dice = listOf(a, b)
            var secondFirstPending = true
            var turns = 0
            val whiteLevel = if (game % 2 == 0) 1 else 5
            val blackLevel = if (game % 2 == 0) 5 else 1
            while (turns < maxTurns && position.off(Side.WHITE) < 15 && position.off(Side.BLACK) < 15) {
                if (turns >= 2) {
                    val target = when {
                        turns < 10 -> opening
                        turns < 35 -> middle
                        else -> endgame
                    }
                    if (target.size < quota) target += PositionSample(position, side, turns)
                }
                val double = dice.distinct().size == 1
                val isSecondFirst = secondFirstPending && side == openingSide.opponent()
                val allowTwo = isSecondFirst && double && dice[0] in setOf(3, 4, 6)
                if (isSecondFirst) secondFirstPending = false
                val paths = Rules.legalMovePaths(position, side, dice, 0, allowTwo)
                var remaining = dice.toMutableList()
                var headMoves = 0
                var currentPaths = paths
                var guard = 0
                while (currentPaths.isNotEmpty() && currentPaths.any { it.isNotEmpty() } && guard++ < 4) {
                    val legal = currentPaths.mapNotNull { it.firstOrNull() }.distinct()
                    if (legal.isEmpty()) break
                    val level = if (side == Side.WHITE) whiteLevel else blackLevel
                    val move = Bot.chooseMove(position, side, legal, remaining, headMoves, level, allowTwo)
                    val matching = currentPaths.filter { it.firstOrNull() == move }
                    if (matching.isEmpty()) break
                    position = Rules.apply(position, side, move)
                    currentPaths = matching.map { it.drop(1) }
                    remaining.remove(move.die)
                    if (move.from == side.head) headMoves++
                    if (position.off(side) >= 15) break
                }
                turns++
                side = side.opponent()
                val nextA = random.nextInt(1, 7)
                val nextB = random.nextInt(1, 7)
                dice = if (nextA == nextB) listOf(nextA, nextA, nextA, nextA)
                    else listOf(nextA, nextB)
            }
            game++
        }
        val result = (opening + middle + endgame).take(count)
        require(result.size >= count / 2) {
            "Could not generate enough teacher positions; generated " + result.size
        }
        return result
    }

    private fun playSelfPlayGame(
        evaluator: NeuralValueNetworkV2,
        neuralSide: Side,
        random: Random,
        maxTurns: Int
    ): GameResult? {
        Bot.resetOpponentStyle()
        var position = Position.initial()
        var a = random.nextInt(1, 7)
        var b = random.nextInt(1, 7)
        while (a == b) {
            a = random.nextInt(1, 7); b = random.nextInt(1, 7)
        }
        val openingSide = if (a > b) Side.WHITE else Side.BLACK
        var side = openingSide
        var secondFirstPending = true
        var dice = listOf(a, b)
        var turns = 0
        val samples = mutableListOf<PositionSample>()

        while (turns < maxTurns) {
            if (side == neuralSide) samples += PositionSample(position, side, turns)
            val double = dice.distinct().size == 1
            val isSecondFirst = secondFirstPending && side == openingSide.opponent()
            val allowTwo = isSecondFirst && double && dice[0] in setOf(3, 4, 6)
            if (isSecondFirst) secondFirstPending = false
            var paths = Rules.legalMovePaths(position, side, dice, 0, allowTwo)
            var remaining = dice.toMutableList()
            var headMoves = 0
            var guard = 0
            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && guard++ < 4) {
                val legal = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legal.isEmpty()) break
                val chosen = if (side == neuralSide) {
                    paths.mapNotNull { path ->
                        val next = path.fold(position) { current, move -> Rules.apply(current, side, move) }
                        val score = if (next.off(neuralSide) >= 15) 1.0
                            else evaluator.probability(next, neuralSide)
                        path.firstOrNull()?.let { it to score }
                    }.maxByOrNull { it.second }?.first ?: legal.first()
                } else {
                    Bot.chooseMove(position, side, legal, remaining, headMoves, 5, allowTwo)
                }
                val matching = paths.filter { it.firstOrNull() == chosen }
                if (matching.isEmpty()) break
                position = Rules.apply(position, side, chosen)
                paths = matching.map { it.drop(1) }
                remaining.remove(chosen.die)
                if (chosen.from == side.head) headMoves++
                if (position.off(side) >= 15) {
                    Bot.resetOpponentStyle()
                    return GameResult(side, samples)
                }
            }
            turns++
            side = side.opponent()
            val nextA = random.nextInt(1, 7)
            val nextB = random.nextInt(1, 7)
            dice = if (nextA == nextB) listOf(nextA, nextA, nextA, nextA)
                else listOf(nextA, nextB)
        }
        Bot.resetOpponentStyle()
        return null
    }
}
