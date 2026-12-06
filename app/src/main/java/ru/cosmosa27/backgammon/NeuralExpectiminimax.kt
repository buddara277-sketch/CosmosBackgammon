package ru.cosmosa27.backgammon

/**
 * Expectiminimax search shared by both neural models.
 *
 * Every future turn is generated exclusively by Rules.legalMovePaths and
 * applied through Rules.apply. Future dice are enumerated as 21 outcomes
 * with their correct frequencies (total weight 36).
 */
internal object NeuralExpectiminimax {
    internal data class DiceOutcome(val dice: List<Int>, val weight: Int)

    internal val allDiceOutcomes: List<DiceOutcome> = buildList {
        for (a in 1..6) for (b in a..6) {
            add(DiceOutcome(if (a == b) listOf(a, a, a, a) else listOf(a, b), if (a == b) 1 else 2))
        }
    }

    private data class Key(
        val points: List<Int>,
        val whiteOff: Int,
        val blackOff: Int,
        val side: Side,
        val perspective: Side,
        val turnsLeft: Int
    )

    private const val REPLY_WIDTH = 8
    private const val NODE_LIMIT_PER_ROOT = 6_000

    fun chooseMove(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        legalFirstMoves: List<Move>,
        evaluator: NeuralPositionEvaluator,
        depth: Int = 2
    ): Move = chooseMoveScored(
        position, side, dice, headMoves, allowTwoFromHead, legalFirstMoves, depth
    ) { state, perspective ->
        StrategicEvaluator.blend(state, perspective, evaluator.value(state, perspective), 0.62)
    }

    fun chooseMoveV2(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        legalFirstMoves: List<Move>,
        evaluator: NeuralValueNetworkV2,
        depth: Int = 2
    ): Move = chooseMoveScored(
        position, side, dice, headMoves, allowTwoFromHead, legalFirstMoves, depth
    ) { state, perspective ->
        val neural = evaluator.probability(state, perspective) * 2.0 - 1.0
        StrategicEvaluator.blend(state, perspective, neural, 0.70)
    }

    private fun chooseMoveScored(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        legalFirstMoves: List<Move>,
        depth: Int,
        scorer: (Position, Side) -> Double
    ): Move {
        require(legalFirstMoves.isNotEmpty())
        require(depth >= 1)
        val paths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            .filter { it.isNotEmpty() && it.first() in legalFirstMoves }
        if (paths.isEmpty()) return legalFirstMoves.first()

        var bestPath = paths.maxByOrNull { path ->
            scorer(applyPath(position, side, path), side)
        } ?: return legalFirstMoves.first()
        var bestValue = Double.NEGATIVE_INFINITY

        for (path in paths) {
            val next = applyPath(position, side, path)
            val context = HashMap<Key, Double>()
            val value = if (next.off(side) >= 15) 1.0
                else expect(next, side.opponent(), side, depth - 1, scorer, context, intArrayOf(0))
            if (value > bestValue) {
                bestValue = value
                bestPath = path
            }
        }
        return bestPath.first().takeIf { it in legalFirstMoves } ?: legalFirstMoves.first()
    }

    private fun expect(
        position: Position,
        side: Side,
        perspective: Side,
        turnsLeft: Int,
        scorer: (Position, Side) -> Double,
        memo: MutableMap<Key, Double>,
        nodes: IntArray
    ): Double {
        if (position.off(perspective) >= 15) return 1.0
        if (position.off(perspective.opponent()) >= 15) return -1.0
        if (nodes[0]++ >= NODE_LIMIT_PER_ROOT || turnsLeft <= 0) {
            return scorer(position, perspective)
        }

        val key = Key(position.points, position.whiteOff, position.blackOff, side, perspective, turnsLeft)
        memo[key]?.let { return it }

        var weighted = 0.0
        var totalWeight = 0
        for (outcome in allDiceOutcomes) {
            val paths = Rules.legalMovePaths(position, side, outcome.dice, 0, false)
            val outcomeValue = if (paths.isEmpty()) {
                expect(position, side.opponent(), perspective, turnsLeft - 1, scorer, memo, nodes)
            } else {
                val ranked = paths.map { path ->
                    val next = applyPath(position, side, path)
                    Triple(path, next, scorer(next, perspective))
                }.sortedBy { it.third }
                val candidates = if (ranked.size > REPLY_WIDTH) {
                    if (side == perspective) ranked.takeLast(REPLY_WIDTH)
                    else ranked.take(REPLY_WIDTH)
                } else ranked
                var best = if (side == perspective) Double.NEGATIVE_INFINITY
                    else Double.POSITIVE_INFINITY
                for ((_, next, _) in candidates) {
                    val value = if (next.off(perspective) >= 15) 1.0
                        else if (next.off(perspective.opponent()) >= 15) -1.0
                        else expect(next, side.opponent(), perspective, turnsLeft - 1, scorer, memo, nodes)
                    if (side == perspective) best = maxOf(best, value)
                    else best = minOf(best, value)
                }
                best
            }
            weighted += outcomeValue * outcome.weight
            totalWeight += outcome.weight
        }

        val result = if (totalWeight == 0) scorer(position, perspective) else weighted / totalWeight
        memo[key] = result
        return result
    }

    private fun applyPath(start: Position, side: Side, path: List<Move>): Position {
        var current = start
        for (move in path) current = Rules.apply(current, side, move)
        return current
    }
}
