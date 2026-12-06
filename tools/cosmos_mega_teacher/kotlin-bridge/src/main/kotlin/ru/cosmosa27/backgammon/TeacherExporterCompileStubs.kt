package ru.cosmosa27.backgammon

/**
 * Compile-only fixtures for dependencies of the legacy exporter.
 * They are isolated to the Mega Teacher JVM bridge and are never shipped in the app.
 */
internal object Bot {
    fun resetOpponentStyle() = Unit

    fun chooseMove(
        position: Position,
        side: Side,
        moves: List<Move>,
        dice: List<Int>,
        headMoves: Int,
        difficulty: Int,
        allowTwoFromHead: Boolean
    ): Move = moves.first()
}

internal object NeuralPositionEvaluator {
    const val INPUTS: Int = 194
    fun encode(position: Position, side: Side): FloatArray = FloatArray(INPUTS)
    fun encodeNardeAiCompatible(position: Position, side: Side): FloatArray =
        FloatArray(INPUTS)
}

internal object LongNardeSearchTeacher {
    fun probability(position: Position, side: Side, plies: Int): Double = 0.5
}
