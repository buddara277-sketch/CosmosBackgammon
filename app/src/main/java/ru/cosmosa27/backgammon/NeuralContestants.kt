package ru.cosmosa27.backgammon

import android.content.res.AssetManager

/**
 * Runtime registry for the three trained contestants.
 *
 * Orion/Nova use the exact NardeAI-compatible 194-feature encoder from training.
 * Alice uses her sigmoid-logit adapter and legacy Cosmos feature encoding.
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
            val orionSnapshot = assets.open("orion128.txt").bufferedReader().use { it.readText() }
            val novaSnapshot = assets.open("nova64.txt").bufferedReader().use { it.readText() }
            val aliceSnapshot = assets.open("alice64.txt").bufferedReader().use { it.readText() }

            // Parse all snapshots before publishing any of them, so a partial load
            // can never leave the game with a mixed set of trained contestants.
            val parsedOrion = NeuralPositionEvaluator.deserialize(orionSnapshot)
            val parsedNova = NeuralPositionEvaluator.deserialize(novaSnapshot)
            val parsedAlice = AliceEnsembleEvaluator.deserialize(aliceSnapshot)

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
     * Contestant ids: 1 Orion128, 2 Nova64, 3 Alice64.
     * Uses the same depth-1 expectiminimax policy as the completed tournament.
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
        val evaluator = when (contestant) {
            1 -> orion
            2 -> nova
            3 -> alice
            else -> null
        } ?: error("Trained contestant $contestant is not loaded")

        return NeuralExpectiminimax.chooseMove(
            position = position,
            side = side,
            dice = dice,
            headMoves = headMoves,
            allowTwoFromHead = allowTwoFromHead,
            legalFirstMoves = legalFirstMoves,
            evaluator = evaluator,
            depth = 1
        )
    }
}
