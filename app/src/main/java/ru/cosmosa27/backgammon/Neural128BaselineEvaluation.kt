package ru.cosmosa27.backgammon

import kotlin.random.Random

/** Independent held-out evaluation of the trained 128x128 network against frozen 64x64. */
internal object Neural128BaselineEvaluation {
    data class Report(
        val positions: Int,
        val brier64: Double,
        val brier128: Double,
        val improvementPercent: Double,
        val moveAgreement128: Double,
        val outputMin: Double,
        val outputMax: Double,
        val outputMean: Double
    ) {
        fun asText(): String = buildString {
            appendLine("COSMOS 128x128 VS FROZEN 64x64")
            appendLine("validationPositions=" + positions)
            appendLine("teacher=two-ply-long-narde-expectiminimax")
            appendLine("brier64=" + brier64)
            appendLine("brier128=" + brier128)
            appendLine("brierImprovementVs64Percent=" + improvementPercent)
            appendLine("teacherMoveAgreement128=" + moveAgreement128)
            appendLine("outputMin=" + outputMin)
            appendLine("outputMax=" + outputMax)
            appendLine("outputMean=" + outputMean)
        }
    }

    private data class PositionSample(val position: Position, val side: Side, val turn: Int)

    fun evaluate(
        neural64Snapshot: String,
        neural128Snapshot: String,
        positions: Int = 400,
        seed: Int = 20261209,
        maxTurns: Int = 700
    ): Report {
        require(positions >= 30)
        val model64 = NeuralPositionEvaluator.deserialize(neural64Snapshot)
        val model128 = NeuralValueNetworkV2.deserialize(neural128Snapshot)
        val heldOut = buildPositions(positions, seed, maxTurns)

        var error64 = 0.0
        var error128 = 0.0
        var minOutput = 1.0
        var maxOutput = 0.0
        var outputSum = 0.0
        for (sample in heldOut) {
            val features = NeuralPositionEvaluator.encode(sample.position, sample.side)
            val target = LongNardeSearchTeacher.probability(sample.position, sample.side, 2)
            val p64 = ((model64.valueFeatures(features) + 1.0) / 2.0).coerceIn(0.0, 1.0)
            val p128 = model128.probabilityFeatures(features)
            error64 += (p64 - target) * (p64 - target)
            error128 += (p128 - target) * (p128 - target)
            minOutput = minOf(minOutput, p128)
            maxOutput = maxOf(maxOutput, p128)
            outputSum += p128
        }

        var agreements = 0
        var compared = 0
        for ((index, sample) in heldOut.withIndex()) {
            val dieA = index % 6 + 1
            val dieB = (index / 6) % 6 + 1
            val dice = if (dieA == dieB) listOf(dieA, dieA, dieA, dieA)
                else listOf(dieA, dieB)
            val paths = Rules.legalMovePaths(sample.position, sample.side, dice, 0, false)
                .filter { it.isNotEmpty() }
            if (paths.isEmpty()) continue
            val candidates = paths.map { path ->
                var next = sample.position
                for (move in path) next = Rules.apply(next, sample.side, move)
                path to next
            }.distinctBy { (_, next) -> listOf(next.points, next.whiteOff, next.blackOff) }
            val netMove = candidates.maxByOrNull { (_, next) ->
                model128.probability(next, sample.side)
            }?.first?.firstOrNull()
            val teacherMove = candidates.maxByOrNull { (_, next) ->
                LongNardeSearchTeacher.probability(next, sample.side, 1)
            }?.first?.firstOrNull()
            if (netMove != null && teacherMove != null) {
                compared++
                if (netMove == teacherMove) agreements++
            }
        }

        val brier64 = error64 / heldOut.size
        val brier128 = error128 / heldOut.size
        return Report(
            positions = heldOut.size,
            brier64 = brier64,
            brier128 = brier128,
            improvementPercent = if (brier64 <= 0.0) 0.0
                else (brier64 - brier128) / brier64 * 100.0,
            moveAgreement128 = if (compared == 0) 0.0 else agreements.toDouble() / compared,
            outputMin = minOutput,
            outputMax = maxOutput,
            outputMean = outputSum / heldOut.size
        )
    }

    private fun buildPositions(count: Int, seed: Int, maxTurns: Int): List<PositionSample> {
        val opening = mutableListOf<PositionSample>()
        val middle = mutableListOf<PositionSample>()
        val endgame = mutableListOf<PositionSample>()
        val quota = (count + 2) / 3
        val diceRandom = Random(seed)
        var game = 0
        while ((opening.size < quota || middle.size < quota || endgame.size < quota) && game < 10000) {
            Bot.resetOpponentStyle()
            val moveRandom = Random(seed.toLong() xor (game.toLong() * 7919L))
            var position = Position.initial()
            var a = diceRandom.nextInt(1, 7)
            var b = diceRandom.nextInt(1, 7)
            while (a == b) {
                a = diceRandom.nextInt(1, 7)
                b = diceRandom.nextInt(1, 7)
            }
            val openingSide = if (a > b) Side.WHITE else Side.BLACK
            var side = openingSide
            var dice = listOf(a, b)
            var secondFirstPending = true
            var turns = 0
            val whiteLevel = if (game % 2 == 0) 1 else 5
            val blackLevel = if (game % 2 == 0) 5 else 1

            while (turns < maxTurns &&
                position.off(Side.WHITE) < 15 && position.off(Side.BLACK) < 15
            ) {
                if (turns >= 2) {
                    val bucket = when {
                        turns < 10 -> opening
                        turns < 35 -> middle
                        else -> endgame
                    }
                    if (bucket.size < quota) bucket += PositionSample(position, side, turns)
                }

                val double = dice.distinct().size == 1
                val isSecondFirst = secondFirstPending && side == openingSide.opponent()
                val allowTwo = isSecondFirst && double && dice[0] in setOf(3, 4, 6)
                if (isSecondFirst) secondFirstPending = false

                var paths = Rules.legalMovePaths(position, side, dice, 0, allowTwo)
                val remaining = dice.toMutableList()
                var headMoves = 0
                var guard = 0
                while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && guard++ < 4) {
                    val legal = paths.mapNotNull { it.firstOrNull() }.distinct()
                    if (legal.isEmpty()) break
                    val level = if (side == Side.WHITE) whiteLevel else blackLevel
                    val move = Bot.chooseMove(
                        position, side, legal, remaining, headMoves, level, allowTwo,
                        random = moveRandom
                    )
                    val matching = paths.filter { it.firstOrNull() == move }
                    if (matching.isEmpty()) break
                    position = Rules.apply(position, side, move)
                    paths = matching.map { it.drop(1) }
                    remaining.remove(move.die)
                    if (move.from == side.head) headMoves++
                    if (position.off(side) >= 15) break
                }

                turns++
                side = side.opponent()
                val nextA = diceRandom.nextInt(1, 7)
                val nextB = diceRandom.nextInt(1, 7)
                dice = if (nextA == nextB) listOf(nextA, nextA, nextA, nextA)
                    else listOf(nextA, nextB)
            }
            game++
        }
        val result = (opening + middle + endgame).take(count)
        require(result.size >= count / 2) {
            "Insufficient held-out positions: generated " + result.size
        }
        return result
    }
}
