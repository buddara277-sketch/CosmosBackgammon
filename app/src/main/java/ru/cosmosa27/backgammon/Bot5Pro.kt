package ru.cosmosa27.backgammon

/**
 * Bot5 Pro: a separate deterministic strategy profile.
 *
 * It reuses the bounded, iterative-deepening search architecture but has its
 * own explicit positional objective: 40% race tempo, 30% board coverage,
 * 20% point-building / blockade, and 10% distribution / safety.
 *
 * It never changes Bot5, its production weights, or any neural checkpoint.
 */
internal object Bot5Pro {
    fun chooseMove(
        position: Position,
        side: Side,
        legalFirstMoves: List<Move>,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean = false
    ): Move {
        require(legalFirstMoves.isNotEmpty())
        return Bot5ProSearch.chooseMove(
            position = position,
            side = side,
            dice = dice,
            headMoves = headMoves,
            allowTwoFromHead = allowTwoFromHead,
            legalFirstMoves = legalFirstMoves
        )
    }
}
