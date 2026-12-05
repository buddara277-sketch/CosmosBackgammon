package ru.cosmosa27.backgammon

import kotlin.random.Random

/**
 * Пять уровней сложности.
 * Уровни 1–3 оставлены лёгкими; 4 и 5 считают целый ход и оценивают
 * не только гонку шашек, но и стратегическую структуру позиции.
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
        if (level <= 1) return moves.random()

        if (level <= 3) {
            val depth = if (level == 2) 0 else 1
            val width = if (level == 2) 1 else 8
            return moves.maxBy { move ->
                val rest = dice.toMutableList().also { it.remove(move.die) }
                val nextHead = headMoves + if (move.from == side.head) 1 else 0
                val next = Rules.apply(position, side, move)
                search(next, side, rest, nextHead, depth, width, allowTwoFromHead) +
                    if (move.to == -1) 18.0 else 0.0
            }
        }

        // Уровень 4: полный свой ход + лучший найденный полный ответ соперника.
        // Уровень 5: более широкий поиск вариантов полного ответа соперника.
        val ownWidth = if (level == 4) 12 else 18
        val replyWidth = if (level == 4) 1 else 5
        val candidates = completeTurnBeam(
            position, side, dice, headMoves, allowTwoFromHead, ownWidth
        )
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
     * Ожидаемая оценка после ответа соперника для всех 21 различных бросков.
     * Невыполнимые ходы пропускаются; веса учитывают вероятность каждого броска.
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
                val paths = opponentTurnBeam(position, opponent, roll, replyWidth)
                val worstForUs = paths.minOfOrNull { evaluate(it, side) }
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
        // Ответ просчитывается до исчерпания всех костей броска:
        // 2 шага для обычного броска и до 4 для дубля.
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
            // Соперник выбирает минимальную для нас оценку.
            beam = expanded.sortedByDescending { evaluate(it.position, opponent) }.take(width)
        }
        return beam.map { it.position }
    }

    private fun search(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        depth: Int,
        width: Int,
        allowTwoFromHead: Boolean
    ): Double {
        val base = evaluate(position, side)
        if (depth == 0 || dice.isEmpty()) return base
        val moves = Rules.legalMoves(position, side, dice, headMoves, allowTwoFromHead)
        if (moves.isEmpty()) return base
        val ranked = moves.map { move ->
            val rest = dice.toMutableList().also { it.remove(move.die) }
            val head = headMoves + if (move.from == side.head) 1 else 0
            move to Triple(Rules.apply(position, side, move), rest, head)
        }.sortedByDescending { evaluate(it.second.first, side) }
            .take(width.coerceAtLeast(1))
        return ranked.maxOf { (_, pair) ->
            search(pair.first, side, pair.second, pair.third, depth - 1, width, allowTwoFromHead)
        }
    }

    /** Позиционная оценка с точки зрения side; выше — лучше для этой стороны. */
    private fun evaluate(position: Position, side: Side): Double =
        sideScore(position, side) - sideScore(position, side.opponent())

    private fun sideScore(position: Position, side: Side): Double {
        var pip = 0.0
        var madePoints = 0
        var excessStack = 0
        var homeCheckers = 0
        var homePoints = 0
        var longestPrime = 0
        var currentPrime = 0
        var blockadePressure = 0.0

        for (progress in 0..23) {
            val point = side.pointAt(progress)
            val count = maxOf(0, position.points[point] * side.sign)
            if (count >= 2) {
                madePoints++
                currentPrime++
                longestPrime = maxOf(longestPrime, currentPrime)
                // Закрытый пункт задерживает шашки соперника, ещё не прошедшие его.
                val enemyProgressAtPoint = side.opponent().progress(point)
                val enemyBehind = position.points.indices.sumOf { enemyPoint ->
                    if (side.opponent().progress(enemyPoint) < enemyProgressAtPoint)
                        maxOf(0, position.points[enemyPoint] * side.opponent().sign)
                    else 0
                }
                blockadePressure += enemyBehind * 0.32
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
            off * 30.0 +
            madePoints * 4.2 +
            longestPrime * longestPrime * 1.35 +
            blockadePressure +
            homeCheckers * 0.85 +
            homePoints * 1.1 -
            excessStack * 0.48 -
            headCount * 1.15
    }
}
