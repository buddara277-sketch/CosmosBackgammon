package ru.cosmosa27.backgammon

import kotlin.math.tanh

/**
 * Bot5 Pro: a separate deterministic strategy profile.
 *
 * It uses the production long-narde rules and a two-ply expectiminimax search,
 * but unlike Bot5 it ranks positions with explicit strategic priorities:
 * 40% race/progress, 30% board coverage, 20% point-building/blockade,
 * 10% distribution/safety.
 *
 * This is an experimental contestant. It never changes Bot5 or model weights.
 */
internal object Bot5Pro {
    private object StrategicEvaluator : PositionValueEvaluator {
        override fun value(position: Position, sideToMove: Side): Double =
            value(position, sideToMove, sideToMove)

        override fun value(position: Position, sideToMove: Side, perspective: Side): Double {
            if (position.off(perspective) >= 15) return 1.0
            if (position.off(perspective.opponent()) >= 15) return -1.0

            val own = profile(position, perspective)
            val other = profile(position, perspective.opponent())

            val progress = ((other.pip - own.pip) / 360.0).coerceIn(-1.0, 1.0)
            val coverage = ((own.occupied - other.occupied) / 24.0).coerceIn(-1.0, 1.0)
            val blockade = (
                0.7 * ((own.made - other.made) / 12.0) +
                    0.3 * ((own.longestPrime - other.longestPrime) / 6.0)
                ).coerceIn(-1.0, 1.0)
            val safety = ((other.isolated - own.isolated) / 15.0).coerceIn(-1.0, 1.0)

            return tanh(
                2.0 * (
                    0.40 * progress +
                        0.30 * coverage +
                        0.20 * blockade +
                        0.10 * safety
                    )
            )
        }
    }

    private data class Profile(
        val pip: Int,
        val occupied: Int,
        val made: Int,
        val longestPrime: Int,
        val isolated: Int
    )

    private fun profile(position: Position, side: Side): Profile {
        var pip = 0
        var occupied = 0
        var made = 0
        var isolated = 0
        var run = 0
        var longestPrime = 0

        for (progress in 0..23) {
            val count = maxOf(0, position.points[side.pointAt(progress)] * side.sign)
            if (count > 0) {
                occupied++
                pip += count * (24 - progress)
            }
            if (count >= 2) {
                made++
                run++
                longestPrime = maxOf(longestPrime, run)
            } else {
                run = 0
                if (count == 1) isolated++
            }
        }

        return Profile(pip, occupied, made, longestPrime, isolated)
    }

    fun chooseMove(
        position: Position,
        side: Side,
        legalFirstMoves: List<Move>,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean = false
    ): Move {
        require(legalFirstMoves.isNotEmpty())
        return NeuralExpectiminimax.chooseMove(
            position = position,
            side = side,
            dice = dice,
            headMoves = headMoves,
            allowTwoFromHead = allowTwoFromHead,
            legalFirstMoves = legalFirstMoves,
            evaluator = StrategicEvaluator,
            depth = 2
        )
    }
}
