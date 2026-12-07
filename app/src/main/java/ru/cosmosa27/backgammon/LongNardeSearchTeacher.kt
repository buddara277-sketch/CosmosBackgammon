package ru.cosmosa27.backgammon

import kotlin.math.exp
import kotlin.math.max

/**
 * Deterministic two-ply expectiminimax teacher for long narde.
 * Uses production Rules for every legal move; heuristic is used only at leaves.
 */
internal object LongNardeSearchTeacher {
    private data class Roll(val dice: List<Int>, val weight: Int)
    private data class Key(
        val points: List<Int>,
        val whiteOff: Int,
        val blackOff: Int,
        val side: Side,
        val perspective: Side,
        val plies: Int
    )

    private val rolls = buildList {
        for (a in 1..6) for (b in a..6) {
            add(Roll(if (a == b) listOf(a, a, a, a) else listOf(a, b), if (a == b) 1 else 2))
        }
    }

    fun probability(position: Position, perspective: Side, plies: Int = 2): Double =
        probability(position, perspective, perspective, plies)

    /** Evaluate a position when the actual side to move differs from the scored perspective. */
    fun probability(
        position: Position,
        sideToMove: Side,
        perspective: Side,
        plies: Int
    ): Double {
        require(plies in 1..3)
        return expect(position, sideToMove, perspective, plies, HashMap())
    }

    private fun expect(
        position: Position,
        side: Side,
        perspective: Side,
        plies: Int,
        memo: MutableMap<Key, Double>
    ): Double {
        if (position.off(perspective) >= 15) return 1.0
        if (position.off(perspective.opponent()) >= 15) return 0.0
        if (plies <= 0) return staticProbability(position, perspective)

        val key = Key(position.points, position.whiteOff, position.blackOff, side, perspective, plies)
        memo[key]?.let { return it }

        var weighted = 0.0
        var total = 0
        for (roll in rolls) {
            val paths = Rules.legalMovePaths(position, side, roll.dice, 0, false)
                .filter { it.isNotEmpty() }
            val outcome = if (paths.isEmpty()) {
                expect(position, side.opponent(), perspective, plies - 1, memo)
            } else {
                val ranked = paths.map { path ->
                    val next = applyPath(position, side, path)
                    path to next
                }.distinctBy { (_, next) ->
                    listOf(next.points, next.whiteOff, next.blackOff)
                }.sortedBy { (_, next) ->
                    val p = staticProbability(next, perspective)
                    if (side == perspective) -p else p
                }.take(6)

                var best = if (side == perspective) Double.NEGATIVE_INFINITY
                    else Double.POSITIVE_INFINITY
                for ((_, next) in ranked) {
                    val value = if (next.off(perspective) >= 15) 1.0
                        else if (next.off(perspective.opponent()) >= 15) 0.0
                        else expect(next, side.opponent(), perspective, plies - 1, memo)
                    if (side == perspective) best = max(best, value)
                    else if (value < best) best = value
                    if ((side == perspective && best >= 1.0) ||
                        (side != perspective && best <= 0.0)
                    ) break
                }
                best
            }
            weighted += outcome * roll.weight
            total += roll.weight
        }
        val result = if (total == 0) staticProbability(position, perspective)
            else weighted / total
        memo[key] = result
        return result
    }

    private fun applyPath(start: Position, side: Side, path: List<Move>): Position {
        var current = start
        for (move in path) current = Rules.apply(current, side, move)
        return current
    }

    private fun staticProbability(position: Position, perspective: Side): Double {
        val difference = sideScore(position, perspective) -
            sideScore(position, perspective.opponent())
        val z = (difference / 34.0).coerceIn(-18.0, 18.0)
        return 1.0 / (1.0 + exp(-z))
    }

    private fun sideScore(position: Position, side: Side): Double {
        var pip = 0.0
        var made = 0
        var prime = 0
        var primeBonus = 0.0
        var home = 0
        var homePoints = 0
        var isolated = 0
        var anchors = 0

        for (progress in 0..23) {
            val point = side.pointAt(progress)
            val count = max(0, position.points[point] * side.sign)
            if (count > 0) pip += count * (24 - progress)
            if (count >= 2) {
                made++
                prime++
                if (progress in 6..14) anchors++
                if (progress >= 18) homePoints++
            } else {
                if (prime >= 2) primeBonus += prime * prime * 1.1
                prime = 0
            }
            if (count == 1) isolated++
            if (progress >= 18) home += count
        }
        if (prime >= 2) primeBonus += prime * prime * 1.1
        val off = position.off(side)
        val allHome = home == 15 - off
        return -pip * (if (allHome) 0.82 else 1.05) +
            off * 38.0 + made * 6.0 + primeBonus +
            anchors * 3.5 + homePoints * 2.2 + home * 1.6 -
            isolated * 0.3
    }
}
