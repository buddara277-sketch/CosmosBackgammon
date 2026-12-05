package ru.cosmosa27.backgammon

import kotlin.random.Random

/**
 * Пять действительно разных уровней:
 * 1 — случайный ход;
 * 2 — простая оценка одного шага с заметной долей ошибок;
 * 3 — расчёт полного собственного броска;
 * 4 — полный свой ход и прогноз полного ответа соперника;
 * 5 — более широкий поиск и прогноз ответа для всех 21 бросков.
 */
object Bot {
    private data class SearchNode(
        val position: Position,
        val dice: List<Int>,
        val headMoves: Int,
        val path: List<Move>
    )

    fun chooseMove(
        position: Position,
        side: Side,
        moves: List<Move>,
        dice: List<Int>,
        headMoves: Int,
        difficulty: Int,
        allowTwoFromHead: Boolean = false
    ): Move {
        require(moves.isNotEmpty())
        val level = difficulty.coerceIn(1, 5)

        // Новичок не строит стратегию: выбирает любой допустимый ход.
        if (level == 1) return moves.random()

        // Лёгкий бот смотрит только на результат одного шага и часто ошибается.
        if (level == 2) {
            return moves.maxBy { move ->
                val next = Rules.apply(position, side, move)
                evaluate(next, side) + Random.nextDouble(-17.0, 17.0)
            }
        }

        // Средний и сильные уровни сначала строят варианты полного своего броска.
        val ownWidth = when (level) {
            3 -> 6
            4 -> 10
            else -> 18
        }
        val candidates = completeTurnBeam(
            position, side, dice, headMoves, allowTwoFromHead, ownWidth
        )
        if (candidates.isEmpty()) return moves.first()

        // Средний уровень не предсказывает соперника, только старается
        // завершить собственный бросок в наиболее выгодной позиции.
        if (level == 3) {
            return candidates.maxBy { node ->
                evaluate(node.position, side) + Random.nextDouble(-1.8, 1.8)
            }.path.firstOrNull() ?: moves.first()
        }

        // Сильный оценивает полный ответ соперника; мастер делает более широкий поиск.
        val replyWidth = if (level == 4) 2 else 5
        val best = candidates.maxByOrNull { node ->
            expectedOpponentReply(node.position, side, replyWidth)
        }
        return best?.path?.firstOrNull() ?: moves.first()
    }

    private fun completeTurnBeam(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        width: Int
    ): List<SearchNode> {
        var beam = listOf(SearchNode(position, dice, headMoves, emptyList()))
        var remainingSteps = dice.size
        while (remainingSteps-- > 0) {
            val expanded = mutableListOf<SearchNode>()
            for (node in beam) {
                if (node.dice.isEmpty()) {
                    expanded += node
                    continue
                }
                val legal = Rules.legalMoves(
                    node.position, side, node.dice, node.headMoves, allowTwoFromHead
                )
                if (legal.isEmpty()) {
                    expanded += node
                    continue
                }
                for (move in legal) {
                    val rest = node.dice.toMutableList().also { it.remove(move.die) }
                    val nextHead = node.headMoves + if (move.from == side.head) 1 else 0
                    expanded += SearchNode(
                        Rules.apply(node.position, side, move),
                        rest,
                        nextHead,
                        node.path + move
                    )
                }
            }
            if (expanded.isEmpty()) break
            beam = expanded
                .sortedByDescending { evaluate(it.position, side) }
                .take(width)
        }
        return beam.filter { it.path.isNotEmpty() }
    }

    /**
     * Средняя ожидаемая оценка после полного ответа соперника для всех 21
     * различных бросков. Дубли разворачиваются в четыре отдельные кости.
     */
    private fun expectedOpponentReply(
        position: Position,
        side: Side,
        replyWidth: Int
    ): Double {
        val opponent = side.opponent()
        var weightedScore = 0.0
        var totalWeight = 0

        for (first in 1..6) {
            for (second in first..6) {
                val roll = if (first == second) {
                    listOf(first, first, first, first)
                } else {
                    listOf(first, second)
                }
                val replies = opponentTurnBeam(position, opponent, roll, replyWidth)
                val worstForUs = replies.minOfOrNull { evaluate(it, side) }
                    ?: evaluate(position, side)
                val weight = if (first == second) 1 else 2
                weightedScore += worstForUs * weight
                totalWeight += weight
            }
        }
        return if (totalWeight == 0) evaluate(position, side)
            else weightedScore / totalWeight
    }

    private fun opponentTurnBeam(
        position: Position,
        opponent: Side,
        dice: List<Int>,
        width: Int
    ): List<Position> {
        var beam = listOf(SearchNode(position, dice, 0, emptyList()))
        var remainingSteps = dice.size
        while (remainingSteps-- > 0) {
            val expanded = mutableListOf<SearchNode>()
            for (node in beam) {
                if (node.dice.isEmpty()) {
                    expanded += node
                    continue
                }
                val legal = Rules.legalMoves(node.position, opponent, node.dice, node.headMoves)
                if (legal.isEmpty()) {
                    expanded += node
                    continue
                }
                for (move in legal) {
                    val rest = node.dice.toMutableList().also { it.remove(move.die) }
                    val nextHead = node.headMoves + if (move.from == opponent.head) 1 else 0
                    expanded += SearchNode(
                        Rules.apply(node.position, opponent, move),
                        rest,
                        nextHead,
                        node.path + move
                    )
                }
            }
            if (expanded.isEmpty()) return beam.map { it.position }
            // Оставляем лучшие для соперника продолжения, чтобы не раздувать поиск.
            beam = expanded
                .sortedByDescending { evaluate(it.position, opponent) }
                .take(width)
        }
        return beam.map { it.position }
    }

    /** Позиционная оценка с точки зрения side; выше — лучше для этой стороны. */
    private fun evaluate(position: Position, side: Side): Double =
        sideScore(position, side) - sideScore(position, side.opponent())

    private fun sideScore(position: Position, side: Side): Double {
        var pip = 0.0
        var madePoints = 0
        var occupiedPoints = 0
        var excessStack = 0
        var homeCheckers = 0
        var homePoints = 0
        var madeHomePoints = 0
        var longestPrime = 0
        var currentPrime = 0
        var blockadePressure = 0.0

        for (progress in 0..23) {
            val point = side.pointAt(progress)
            val count = maxOf(0, position.points[point] * side.sign)

            if (count > 0) occupiedPoints++
            if (count >= 2) {
                madePoints++
                if (progress >= 18) madeHomePoints++
                currentPrime++
                longestPrime = maxOf(longestPrime, currentPrime)

                // Закрытый пункт задерживает шашки соперника, которые ещё не прошли его.
                val enemyProgressAtPoint = side.opponent().progress(point)
                val enemyBehind = position.points.indices.sumOf { enemyPoint ->
                    if (side.opponent().progress(enemyPoint) < enemyProgressAtPoint)
                        maxOf(0, position.points[enemyPoint] * side.opponent().sign)
                    else 0
                }
                blockadePressure += enemyBehind * 0.45
            } else {
                currentPrime = 0
            }

            if (count == 1) currentPrime = 0
            if (count > 2) excessStack += count - 2
            if (count > 0) {
                pip += count * (24 - progress)
                if (progress >= 18) {
                    homeCheckers += count
                    homePoints++
                }
            }
        }

        val off = position.off(side)
        val headCount = maxOf(0, position.points[side.head] * side.sign)
        return -pip +
            off * 34.0 +
            madePoints * 5.8 +
            longestPrime * longestPrime * 1.55 +
            blockadePressure +
            occupiedPoints * 0.35 +
            homeCheckers * 1.15 +
            homePoints * 1.4 +
            madeHomePoints * 2.6 -
            excessStack * 0.55 -
            headCount * 1.7
    }
}
