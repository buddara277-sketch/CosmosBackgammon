package ru.cosmosa27.backgammon

enum class Side(val sign: Int) {
    WHITE(1), BLACK(-1);
    val head: Int get() = if (this == WHITE) 0 else 12
    fun opponent(): Side = if (this == WHITE) BLACK else WHITE
}

data class Move(val from: Int, val to: Int, val die: Int)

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
