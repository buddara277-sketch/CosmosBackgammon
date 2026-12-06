package ru.cosmosa27.backgammon

/** Shared value-evaluator contract for expectiminimax search. */
internal interface PositionValueEvaluator {
    /** Returns a value in [-1, 1] from the requested side's perspective. */
    fun value(position: Position, sideToMove: Side): Double
}
