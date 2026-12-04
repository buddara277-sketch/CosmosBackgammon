package ru.cosmosa27.backgammon

/**
 * Чистые правила длинных нард: направление движения, закрытые пункты,
 * правило головы, использование максимального числа костей и вынос шашек.
 */
object Rules {
    fun legalMoves(position: Position, side: Side, dice: List<Int>, headMoves: Int, isDoubleRoll: Boolean = dice.size >= 2 && dice.distinct().size == 1): List<Move> {
        if (dice.isEmpty()) return emptyList()
        val sequences = sequences(position, side, dice, headMoves, isDoubleRoll)
        val maxLength = sequences.maxOfOrNull { it.size } ?: 0
        if (maxLength == 0) return emptyList()
        var best = sequences.filter { it.size == maxLength }
        // Если из двух разных костей можно использовать только одну, обязателен больший кубик.
        if (maxLength == 1 && dice.distinct().size == 2) {
            val high = dice.maxOrNull()!!
            val highSequences = best.filter { it.firstOrNull()?.die == high }
            if (highSequences.isNotEmpty()) best = highSequences
        }
        return best.mapNotNull { it.firstOrNull() }.distinct()
    }

    fun apply(position: Position, side: Side, move: Move): Position {
        require(move.from in 0..23 && move.die in 1..6)
        val board = position.points.toMutableList()
        board[move.from] -= side.sign
        var whiteOff = position.whiteOff
        var blackOff = position.blackOff
        if (move.to == -1) {
            if (side == Side.WHITE) whiteOff++ else blackOff++
        } else {
            require(move.to in 0..23)
            board[move.to] += side.sign
        }
        return Position(board, whiteOff, blackOff)
    }

    private fun sequences(position: Position, side: Side, dice: List<Int>, headMoves: Int, isDouble: Boolean): List<List<Move>> {
        if (dice.isEmpty()) return listOf(emptyList())
        val result = mutableListOf<List<Move>>()
        for (die in dice.distinct()) {
            val remaining = dice.toMutableList().also { it.remove(die) }
            for (move in atomicMoves(position, side, die, headMoves, isDouble)) {
                val next = apply(position, side, move)
                val nextHeadMoves = headMoves + if (move.from == side.head) 1 else 0
                for (tail in sequences(next, side, remaining, nextHeadMoves, isDouble)) {
                    result += listOf(move) + tail
                }
            }
        }
        return if (result.isEmpty()) listOf(emptyList()) else result
    }

    private fun atomicMoves(position: Position, side: Side, die: Int, headMoves: Int, isDouble: Boolean): List<Move> {
        val board = position.points
        val headLimit = if (isDouble) 2 else 1
        val result = mutableListOf<Move>()
        for (from in 0..23) {
            if (board[from] * side.sign <= 0) continue
            if (from == side.head && headMoves >= headLimit) continue
            val to = from + side.sign * die
            if (to in 0..23) {
                if (board[to] * side.sign >= 0) result += Move(from, to, die)
            } else if (allInHome(board, side) && canBearOff(board, side, from, die)) {
                result += Move(from, -1, die)
            }
        }
        return result
    }

    private fun allInHome(board: List<Int>, side: Side): Boolean =
        board.indices.all { board[it] * side.sign <= 0 || isHome(side, it) }

    private fun isHome(side: Side, point: Int) =
        if (side == Side.WHITE) point in 18..23 else point in 0..5

    private fun canBearOff(board: List<Int>, side: Side, from: Int, die: Int): Boolean {
        if (!isHome(side, from)) return false
        val exact = if (side == Side.WHITE) from + die == 24 else from - die == -1
        if (exact) return true
        val overshoot = if (side == Side.WHITE) from + die > 24 else from - die < -1
        if (!overshoot) return false
        // Нельзя выносить шашку с более близкого к выходу пункта, пока есть дальние.
        return if (side == Side.WHITE) {
            (from + 1..23).none { board[it] > 0 }
        } else {
            (0 until from).none { board[it] < 0 }
        }
    }
}
