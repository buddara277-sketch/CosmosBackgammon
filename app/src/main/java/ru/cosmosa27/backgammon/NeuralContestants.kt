package ru.cosmosa27.backgammon

import android.content.res.AssetManager

/**
 * Runtime registry for the three trained contestants.
 *
 * Orion/Nova use the exact NardeAI-compatible 194-feature encoder from training.
 * Alice uses her own sigmoid-logit adapter and legacy Cosmos feature encoding.
 */
internal object NeuralContestants {
    @Volatile private var orion: PositionValueEvaluator? = null
    @Volatile private var nova: PositionValueEvaluator? = null
    @Volatile private var alice: PositionValueEvaluator? = null

    val isReady: Boolean
        get() = orion != null && nova != null && alice != null

    /** Returns null on success, otherwise a short diagnostic for the UI. */
    @Synchronized
    fun configure(assets: AssetManager): String? {
        return try {
            val loadedOrion = assets.open("orion128.txt").bufferedReader().use { it.readText() }
            val loadedNova = assets.open("nova64.txt").bufferedReader().use { it.readText() }
            val loadedAlice = assets.open("alice64.txt").bufferedReader().use { it.readText() }

            val parsedOrion = NeuralPositionEvaluator.deserialize(loadedOrion)
            val parsedNova = NeuralPositionEvaluator.deserialize(loadedNova)
            val parsedAlice = AliceEnsembleEvaluator.deserialize(loadedAlice)

            orion = parsedOrion
            nova = parsedNova
            alice = parsedAlice
            null
        } catch (error: Exception) {
            orion = null
            nova = null
            alice = null
            error.message ?: error.javaClass.simpleName
        }
    }

    /**
     * Scores complete legal turns and returns the first operation of the best path.
     * The rule engine remains the sole authority for legal moves.
     *
     * Contestant ids: 1 Orion128, 2 Nova64, 3 Alice64.
     */
    fun chooseMove(
        position: Position,
        side: Side,
        legalFirstMoves: List<Move>,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        contestant: Int
    ): Move {
        require(legalFirstMoves.isNotEmpty())
        val evaluator = when (contestant) {
            1 -> orion
            2 -> nova
            3 -> alice
            else -> null
        } ?: error("Trained contestant $contestant is not loaded")

        val legalPaths = Rules.legalMovePaths(
            position, side, dice, headMoves, allowTwoFromHead
        ).filter { path -> path.isNotEmpty() && path.first() in legalFirstMoves }

        if (legalPaths.isEmpty()) return legalFirstMoves.first()

        var bestMove = legalFirstMoves.first()
        var bestValue = Double.NEGATIVE_INFINITY

        for (path in legalPaths) {
            val next = applyPath(position, side, path)
            val value = when {
                next.off(side) >= 15 -> 1_000_000.0
                next.off(side.opponent()) >= 15 -> -1_000_000.0
                else -> evaluator.value(next, side)
            }
            if (value > bestValue) {
                bestValue = value
                bestMove = path.first()
            }
        }
        return bestMove
    }

    private fun applyPath(start: Position, side: Side, path: List<Move>): Position {
        var current = start
        for (move in path) current = Rules.apply(current, side, move)
        return current
    }
}
