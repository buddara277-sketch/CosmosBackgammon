package ru.cosmosa27.backgammon

/**
 * Neural full-turn search for Orion128.
 *
 * It ranks complete legal turns with the trained evaluator, then checks the
 * strongest candidates against the opponent's 21 distinct dice outcomes.
 * A hard time budget guarantees a legal fallback on slower devices.
 */
internal object Orion128Search {
    private data class DiceRoll(val dice: List<Int>, val weight: Int)
    private data class BoardKey(
        val points: List<Int>,
        val whiteOff: Int,
        val blackOff: Int
    )
    private data class Candidate(
        val path: List<Move>,
        val position: Position,
        val staticValue: Double
    )

    private val rolls: List<DiceRoll> = buildList {
        for (a in 1..6) for (b in a..6) {
            add(DiceRoll(if (a == b) listOf(a, a, a, a) else listOf(a, b), if (a == b) 1 else 2))
        }
    }

    private const val THINK_BUDGET_NANOS = 90_000_000L
    private const val ROOT_CANDIDATES = 5

    fun chooseMove(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        legalFirstMoves: List<Move>,
        evaluator: NeuralPositionEvaluator
    ): Move {
        require(legalFirstMoves.isNotEmpty())

        val deadline = System.nanoTime() + THINK_BUDGET_NANOS
        val rootPaths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            .filter { it.isNotEmpty() && it.first() in legalFirstMoves }
        if (rootPaths.isEmpty()) return legalFirstMoves.first()

        val values = HashMap<BoardKey, Double>()
        fun value(board: Position): Double {
            val key = BoardKey(board.points, board.whiteOff, board.blackOff)
            return values.getOrPut(key) { evaluator.diagnosticValue(board, side) }
        }

        val candidates = rootPaths.map { path ->
            Candidate(path, applyPath(position, side, path), 0.0)
        }.distinctBy { key(it.position) }
            .map { it.copy(staticValue = value(it.position)) }
            .sortedByDescending { it.staticValue }
            .take(ROOT_CANDIDATES)

        if (candidates.isEmpty()) return legalFirstMoves.first()
        var bestPath = candidates.first().path
        var bestExpected = Double.NEGATIVE_INFINITY

        for (candidate in candidates) {
            var weighted = 0.0
            var totalWeight = 0
            var completed = true

            for (roll in rolls) {
                if (System.nanoTime() >= deadline) {
                    completed = false
                    break
                }

                val opponentPaths = Rules.legalMovePaths(
                    candidate.position, side.opponent(), roll.dice, 0, false
                ).filter { it.isNotEmpty() }

                // The opponent selects its strongest reply: minimum value for us.
                var worstReply = Double.POSITIVE_INFINITY
                if (opponentPaths.isEmpty()) {
                    worstReply = value(candidate.position)
                } else {
                    for (reply in opponentPaths) {
                        if (System.nanoTime() >= deadline) {
                            completed = false
                            break
                        }
                        val afterReply = applyPath(candidate.position, side.opponent(), reply)
                        worstReply = minOf(worstReply, value(afterReply))
                    }
                }
                if (!completed) break
                weighted += worstReply * roll.weight
                totalWeight += roll.weight
            }

            // Never compare a partially evaluated candidate with a complete one.
            if (completed && totalWeight == 36) {
                val expected = weighted / totalWeight
                if (expected > bestExpected) {
                    bestExpected = expected
                    bestPath = candidate.path
                }
            } else {
                break
            }
        }

        return bestPath.firstOrNull()?.takeIf { it in legalFirstMoves }
            ?: legalFirstMoves.first()
    }

    private fun key(position: Position) =
        BoardKey(position.points, position.whiteOff, position.blackOff)

    private fun applyPath(start: Position, side: Side, path: List<Move>): Position {
        var current = start
        for (move in path) current = Rules.apply(current, side, move)
        return current
    }
}
