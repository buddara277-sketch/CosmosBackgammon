package ru.cosmosa27.backgammon

import kotlin.math.max

/**
 * Single Kotlin implementation of the v2 strategic feature terms.
 * Used by both the candidate encoder and the search evaluator.
 */
internal object StrategicPositionFeatures {
    const val COUNT = 12

    fun encode(position: Position, side: Side, moves: List<Move> = emptyList()): FloatArray {
        val post = position.points.toMutableList()
        for (move in moves) {
            require(move.from in 0..23 && (move.to == -1 || move.to in 0..23))
            post[move.from] -= side.sign
            if (move.to != -1) post[move.to] += side.sign
        }
        fun counts(player: Side): List<Int> = post.map { max(0, it * player.sign) }
        fun relative(values: List<Int>, player: Side): List<Int> =
            (0 until 24).map { values[player.pointAt(it)] }
        fun maxPrime(values: List<Int>): Int {
            var best = 0
            var run = 0
            for (value in values) {
                run = if (value > 0) run + 1 else 0
                best = max(best, run)
            }
            return best
        }
        fun primePotential(values: List<Int>, enemy: List<Int>): Int {
            var best = maxPrime(values)
            for (source in 0 until 24) {
                if (values[source] <= 0) continue
                for (distance in 1..6) {
                    val target = source + distance
                    if (target > 23) continue
                    // In long narde, a checker cannot land on an opponent-occupied point.
                    if (values[target] != 0 || enemy[target] != 0) continue
                    val moved = values.toMutableList()
                    moved[source]--
                    moved[target]++
                    best = max(best, maxPrime(moved))
                }
            }
            return best
        }
        fun blockedBehind(own: List<Int>, enemy: List<Int>): Int {
            // Count each trapped checker once, even when an enemy run contains
            // overlapping six-point windows (a seven-point prime has two).
            return (0 until 24).sumOf { progress ->
                if (own[progress] <= 0) return@sumOf 0
                val trapped = (0..18).any { start ->
                    progress < start && (0..5).all { enemy[start + it] > 0 }
                }
                if (trapped) own[progress] else 0
            }.coerceAtMost(15)
        }

        val ownAbsolute = counts(side)
        val opponentAbsolute = counts(side.opponent())
        val ownRelative = relative(ownAbsolute, side)
        val opponentRelative = relative(opponentAbsolute, side.opponent())
        // For blockade/trapped counts, both sides must share the same board direction.
        val opponentOnOwnTrack = relative(opponentAbsolute, side)
        val ownOnOpponentTrack = relative(ownAbsolute, side.opponent())

        fun accessibleHomeEntries(targetSide: Side, enteringSide: Side): Int {
            var accessible = 0
            for (targetHomeProgress in 18..23) {
                val target = targetSide.pointAt(targetHomeProgress)
                // This feature measures open home points, not friendly occupied points.
                // Keep it identical to the Mega Teacher Python v2 encoder.
                if (post[target] != 0) continue
                val targetProgress = enteringSide.progress(target)
                if (targetProgress !in 1..23) continue
                val canEnter = (0 until targetProgress).any { sourceProgress ->
                    val source = enteringSide.pointAt(sourceProgress)
                    post[source] * enteringSide.sign > 0 &&
                        targetProgress - sourceProgress in 1..6
                }
                if (canEnter) accessible++
            }
            return accessible
        }

        return floatArrayOf(
            ownRelative.count { it > 0 } / 24f,
            opponentRelative.count { it > 0 } / 24f,
            ownRelative.sumOf { max(0, it - 2) } / 15f,
            opponentRelative.sumOf { max(0, it - 2) } / 15f,
            maxPrime(ownRelative) / 6f,
            maxPrime(opponentRelative) / 6f,
            primePotential(ownRelative, opponentOnOwnTrack) / 6f,
            primePotential(opponentRelative, ownOnOpponentTrack) / 6f,
            accessibleHomeEntries(side, side.opponent()) / 6f,
            accessibleHomeEntries(side.opponent(), side) / 6f,
            blockedBehind(ownRelative, opponentOnOwnTrack) / 15f,
            blockedBehind(opponentRelative, ownOnOpponentTrack) / 15f
        )
    }

    /** Positive values favor the requested side; weights are deliberately conservative. */
    fun evaluation(position: Position, side: Side): Double {
        val f = encode(position, side)
        // Features are interleaved by side: own at even indices, opponent at odd.
        // Threats/trapped checkers are penalties for the side they belong to.
        val ownScore =
            f[0] * 1.8 - f[2] * 1.35 +
            f[4] * 3.2 + f[6] * 2.2 -
            f[8] * 2.0 - f[10] * 3.0
        val opponentScore =
            f[1] * 1.8 - f[3] * 1.35 +
            f[5] * 3.2 + f[7] * 2.2 -
            f[9] * 2.0 - f[11] * 3.0
        return ownScore - opponentScore
    }
}
