package ru.cosmosa27.backgammon

/**
 * Orion128 full-turn neural search.
 *
 * Every complete legal sequence for the current dice is evaluated with the
 * same trained network. This is the strategy that outperformed the old
 * one-step Greedy baseline in the paired A/B benchmark.
 */
internal object Orion128Search {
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
        val startedAt = System.nanoTime()
        val paths = Rules.legalMovePaths(
            position = position,
            side = side,
            dice = dice,
            headMoves = headMoves,
            allowTwoFromHead = allowTwoFromHead
        ).filter { path -> path.isNotEmpty() && path.first() in legalFirstMoves }

        if (paths.isEmpty()) return legalFirstMoves.first()

        var bestPath = paths.first()
        var bestScore = Double.NEGATIVE_INFINITY
        var neuralEvaluations = 0

        for (path in paths) {
            var leaf = position
            for (move in path) leaf = Rules.apply(leaf, side, move)

            val score = when {
                leaf.off(side) >= 15 -> 2.0
                leaf.off(side.opponent()) >= 15 -> -2.0
                else -> {
                    neuralEvaluations++
                    -evaluator.diagnosticValue(leaf, side.opponent())
                }
            }

            // Stable tie-breaking makes tournament comparisons reproducible.
            if (score > bestScore) {
                bestScore = score
                bestPath = path
            }
        }

        val firstMove = bestPath.firstOrNull() ?: return legalFirstMoves.first()
        check(firstMove in legalFirstMoves) {
            "Orion128 full-turn path is out of sync with legal first moves"
        }

        val elapsedMs = (System.nanoTime() - startedAt) / 1_000_000.0
        System.err.println(
            "ORION_PROFILE strategy=FULL_TURN " +
                "elapsedMs=${"%.3f".format(java.util.Locale.US, elapsedMs)} " +
                "paths=${paths.size} neuralEvaluations=$neuralEvaluations"
        )
        return firstMove
    }
}
