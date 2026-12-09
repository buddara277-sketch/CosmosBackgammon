package ru.cosmosa27.backgammon

enum class Side(val sign: Int) {
    WHITE(1), BLACK(-1);

    // В длинных нардах обе стороны движутся по доске в одном направлении.
    val head: Int get() = if (this == WHITE) 0 else 12
    fun opponent(): Side = if (this == WHITE) BLACK else WHITE
    fun progress(point: Int): Int = (point - head + 24) % 24
    fun pointAt(progress: Int): Int = (head + progress) % 24

    /**
     * Номер домашнего пункта в направлении от желоба к центральной планке.
     * Для белых справа: индексы 23..18 = пункты 1..6.
     * Для чёрных слева: индексы 11..6 = пункты 1..6.
     */
    fun homePointNumber(point: Int): Int? {
        val routeProgress = progress(point)
        return if (routeProgress in 18..23) 24 - routeProgress else null
    }
}

data class Move(val from: Int, val to: Int, val die: Int)

enum class GameResultType(val title: String, val points: Int) {
    ORDINARY("Обычная победа", 1),
    MARS("Марс", 2),
    HOME_MARS("Домашний марс", 3),
    COX("Кокс", 4)
}

data class GameResult(val winner: Side, val type: GameResultType)

/** Maps consumed dice to their original visual slots, including repeated values on doubles. */
internal fun consumedDiceSlots(rolledDice: List<Int>, usedDice: List<Int>): List<Boolean> {
    val consumedByValue = usedDice.groupingBy { it }.eachCount()
    val seenByValue = mutableMapOf<Int, Int>()
    return rolledDice.map { die ->
        val seen = seenByValue.getOrDefault(die, 0)
        seenByValue[die] = seen + 1
        seen < consumedByValue.getOrDefault(die, 0)
    }
}

data class Position(
    val points: List<Int>,
    val whiteOff: Int = 0,
    val blackOff: Int = 0
) {
    init { require(points.size == 24) }
    fun off(side: Side) = if (side == Side.WHITE) whiteOff else blackOff
    fun checkers(side: Side) = points.sumOf { maxOf(0, it * side.sign) } + off(side)

    companion object {
        fun initial() = Position(List(24) { i -> when (i) {
            0 -> 15
            12 -> -15
            else -> 0
        } })
    }
}
