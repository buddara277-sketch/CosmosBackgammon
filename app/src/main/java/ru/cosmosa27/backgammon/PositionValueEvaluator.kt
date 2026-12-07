package ru.cosmosa27.backgammon

/** Shared value-evaluator contract for expectiminimax search. */
internal interface PositionValueEvaluator {
    /** Returns a value in [-1, 1] from the requested perspective. */
    fun value(position: Position, sideToMove: Side): Double

    /**
     * Search-aware overload. Most neural evaluators are side-canonical and need
     * only the perspective; search teachers may also need the actual side to move.
     */
    fun value(position: Position, sideToMove: Side, perspective: Side): Double =
        value(position, perspective)
}
