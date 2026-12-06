package ru.cosmosa27.backgammon

import kotlin.math.tanh

/**
 * Strategic position evaluation shared by heuristic and neural bots.
 *
 * The evaluator never generates or applies moves. Rules remains the single
 * source of legal game transitions; this class only scores reachable positions.
 */
internal object StrategicEvaluator {
    fun raw(position: Position, perspective: Side): Double {
        if (position.off(perspective) >= 15) return 1_000_000.0
        if (position.off(perspective.opponent()) >= 15) return -1_000_000.0
        return sideScore(position, perspective) - sideScore(position, perspective.opponent())
    }

    /** Bounded strategic signal suitable for blending with neural values in [-1, 1]. */
    fun value(position: Position, perspective: Side): Double =
        if (position.off(perspective) >= 15) 1.0
        else if (position.off(perspective.opponent()) >= 15) -1.0
        else tanh(raw(position, perspective) / 85.0)

    fun blend(position: Position, perspective: Side, neuralValue: Double, neuralWeight: Double): Double {
        val weight = neuralWeight.coerceIn(0.0, 1.0)
        return neuralValue.coerceIn(-1.0, 1.0) * weight +
            value(position, perspective) * (1.0 - weight)
    }

    private fun sideScore(position: Position, side: Side): Double {
        var pipCount = 0.0
        var madePoints = 0
        var occupiedPoints = 0
        var homeCheckers = 0
        var homePoints = 0
        var anchorPoints = 0
        var singletons = 0
        var excessStack = 0
        var headCheckers = 0
        var longestPrime = 0
        var currentPrime = 0
        var primePressure = 0.0
        var furthestHome = -1

        for (progress in 0..23) {
            val point = side.pointAt(progress)
            val count = maxOf(0, position.points[point] * side.sign)
            if (count > 0) occupiedPoints++
            if (count >= 2) {
                madePoints++
                currentPrime++
                longestPrime = maxOf(longestPrime, currentPrime)
                if (progress in 6..11) anchorPoints++
                if (progress >= 18) homePoints++
            }
            if (count > 0) {
                if (progress >= 18) {
                    homeCheckers += count
                    furthestHome = maxOf(furthestHome, progress)
                }
                if (progress == 0) headCheckers = count
            } else {
                if (currentPrime >= 2) {
                    val endPoint = side.pointAt(progress - 1)
                    val enemyProgressAtEnd = side.opponent().progress(endPoint)
                    val enemyBehind = (0..23).sumOf { enemyPoint ->
                        if (side.opponent().progress(enemyPoint) < enemyProgressAtEnd)
                            maxOf(0, position.points[enemyPoint] * side.opponent().sign)
                        else 0
                    }
                    primePressure += enemyBehind * currentPrime * 0.42
                }
                currentPrime = 0
            }
            if (count == 1) singletons++
            if (count > 3) excessStack += count - 3
            if (count > 0) pipCount += count * (24 - progress)
        }
        if (currentPrime >= 2) {
            val endPoint = side.pointAt(23)
            val enemyProgressAtEnd = side.opponent().progress(endPoint)
            val enemyBehind = (0..23).sumOf { enemyPoint ->
                if (side.opponent().progress(enemyPoint) < enemyProgressAtEnd)
                    maxOf(0, position.points[enemyPoint] * side.opponent().sign)
                else 0
            }
            primePressure += enemyBehind * currentPrime * 0.42
        }

        var homeGaps = 0
        if (furthestHome >= 18) {
            for (progress in 18..furthestHome) {
                if (position.points[side.pointAt(progress)] * side.sign <= 0) homeGaps++
            }
        }

        val off = position.off(side)
        val remaining = 15 - off
        val allHome = homeCheckers == remaining
        var homeSpread = 0.0
        if (allHome) {
            for (progress in 18..23) {
                val count = maxOf(0, position.points[side.pointAt(progress)] * side.sign)
                homeSpread += minOf(count, 2) * 1.35 - maxOf(0, count - 3) * 1.15
            }
        }

        val primeBonus = when {
            longestPrime >= 6 -> 38.0 + (longestPrime - 6) * 5.0
            longestPrime == 5 -> 25.0
            longestPrime == 4 -> 13.0
            longestPrime == 3 -> 5.0
            else -> 0.0
        }

        return -pipCount * (if (allHome) 0.82 else 1.02) +
            off * 38.0 +
            madePoints * 7.4 +
            occupiedPoints * 1.1 +
            anchorPoints * 8.5 +
            homeCheckers * 1.9 +
            homePoints * 4.0 +
            primeBonus +
            primePressure +
            homeSpread -
            homeGaps * (if (allHome) 3.2 else 0.75) -
            singletons * 0.28 -
            excessStack * 1.25 -
            headCheckers * 2.2
    }
}
