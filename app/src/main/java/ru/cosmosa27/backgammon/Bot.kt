package ru.cosmosa27.backgammon

import kotlin.random.Random

/** Пять уровней: от случайного выбора до ограниченного поиска продолжения хода. */
object Bot {
    fun chooseMove(
        position: Position,
        side: Side,
        moves: List<Move>,
        dice: List<Int>,
        headMoves: Int,
        difficulty: Int,
        isDoubleRoll: Boolean = dice.size >= 2 && dice.distinct().size == 1
    ): Move {
        require(moves.isNotEmpty())
        if (difficulty <= 1) return moves.random()
        val depth = when (difficulty.coerceIn(1, 5)) {
            2 -> 0
            3 -> 1
            4 -> 2
            else -> 3
        }
        val width = when (difficulty.coerceIn(1, 5)) {
            2 -> 1
            3 -> 8
            4 -> 6
            else -> 4
        }
        return moves.maxBy { move ->
            val nextDice = dice.toMutableList().also { it.remove(move.die) }
            val nextHead = headMoves + if (move.from == side.head) 1 else 0
            val next = Rules.apply(position, side, move)
            search(next, side, nextDice, nextHead, depth, width, isDoubleRoll) +
                if (move.to == -1) 18.0 else 0.0
        }
    }

    private fun search(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        depth: Int,
        width: Int,
        isDoubleRoll: Boolean
    ): Double {
        val base = evaluate(position, side)
        if (depth == 0 || dice.isEmpty()) return base
        val moves = Rules.legalMoves(position, side, dice, headMoves, isDoubleRoll)
        if (moves.isEmpty()) return base
        val ranked = moves.map { move ->
            val rest = dice.toMutableList().also { it.remove(move.die) }
            val head = headMoves + if (move.from == side.head) 1 else 0
            move to Triple(Rules.apply(position, side, move), rest, head)
        }.sortedByDescending { evaluate(it.second.first, side) }
            .take(width.coerceAtLeast(1))
        return ranked.maxOf { (_, pair) ->
            search(pair.first, side, pair.second, pair.third, depth - 1, width, isDoubleRoll)
        }
    }

    private fun evaluate(position: Position, side: Side): Double {
        var pip = 0.0
        var madePoints = 0
        var stacks = 0
        for (i in 0..23) {
            val n = maxOf(0, position.points[i] * side.sign)
            if (n == 0) continue
            val distance = if (side == Side.WHITE) 24 - i else i + 1
            pip += n * distance
            if (n >= 2) madePoints++
            if (n > 2) stacks += n - 2
        }
        val off = position.off(side)
        return -pip + off * 28.0 + madePoints * 2.4 - stacks * 0.12 + Random.nextDouble() * 0.015
    }
}
