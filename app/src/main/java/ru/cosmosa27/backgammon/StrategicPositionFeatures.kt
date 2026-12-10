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
        fun primePotential(values: List<Int>): Int {
            var best = maxPrime(values)
            for (source in 0 until 24) {
                if (values[source] <= 0) continue
                for (distance in 1..6) {
                    val target = (source + distance) % 24
                    if (values[target] != 0) continue
                    val moved = values.toMutableList()
                    moved[source]--
                    moved[target]++
                    best = max(best, maxPrime(moved))
                }
            }
            return best
        }
        fun blockedBehind(own: List<Int>, enemy: List<Int>): Int {
            var covered = 0
            for (start in 0 until 24) {
                if ((0..5).all { enemy[(start + it) % 24] > 0 }) {
                    for (progress in 0 until start) covered += own[progress]
                }
            }
            return covered.coerceAtMost(15)
        }

        val ownAbsolute = counts(side)
        val opponentAbsolute = counts(side.opponent())
        val ownRelative = relative(ownAbsolute, side)
        val opponentRelative = relative(opponentAbsolute, side.opponent())

        fun accessibleHomeEntries(targetSide: Side, enteringSide: Side): Int {
            var accessible = 0
            for (progress in 18..23) {
                val target = targetSide.pointAt(progress)
                if (post[target] * targetSide.sign != 0) continue
                val canEnter = (0 until 24).any { sourceProgress ->
                    val source = enteringSide.pointAt(sourceProgress)
                    post[source] * enteringSide.sign > 0 &&
                        (1..6).any { die -> enteringSide.pointAt(sourceProgress + die) == target }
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
            primePotential(ownRelative) / 6f,
            primePotential(opponentRelative) / 6f,
            accessibleHomeEntries(side, side.opponent()) / 6f,
            accessibleHomeEntries(side.opponent(), side) / 6f,
            blockedBehind(ownRelative, opponentRelative) / 15f,
            blockedBehind(opponentRelative, ownRelative) / 15f
        )
    }

    /** Positive values favor the requested side; weights are deliberately conservative. */
    fun evaluation(position: Position, side: Side): Double {
        val f = encode(position, side)
        fun score(offset: Int) =
            f[offset] * 1.8 - f[offset + 2] * 1.35 +
            f[offset + 4] * 3.2 + f[offset + 6] * 2.2 -
            f[offset + 8] * 2.0 - f[offset + 10] * 3.0
        return score(0) - score(1)
    }
}
