package ru.cosmosa27.backgammon

import kotlin.math.max
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Небольшая MLP-оценка позиции по мотивам NardeAI.
 *
 * Вход: 194 признака (24 пункта × 8 унарных признаков + 2 счётчика выноса).
 * Координаты канонизируются относительно оцениваемой стороны:
 * её голова всегда находится в точке 23, а направление движения — к 0.
 *
 * Это экспериментальный модуль. Он не подключён к Bot и не влияет на игру.
 */
internal class NeuralPositionEvaluator(
    private val hidden: Int = 128,
    seed: Int = 20261205
) {
    companion object {
        const val INPUTS = 194
        const val DEFAULT_HIDDEN = 128

        /** NardeAI-style unary encoding, adapted to the local board orientation. */
        fun encode(position: Position, perspective: Side): FloatArray {
            val result = FloatArray(INPUTS)
            for (point in 0 until 24) {
                val progress = perspective.progress(point)
                val canonical = (23 - progress + 24) % 24
                val signed = position.points[point] * perspective.sign
                val mine = max(0, signed)
                val opponent = max(0, -signed)
                val base = canonical * 8
                result[base] = if (mine >= 1) 1f else 0f
                result[base + 1] = if (mine >= 2) 1f else 0f
                result[base + 2] = if (mine >= 3) 1f else 0f
                result[base + 3] = if (mine > 3) (mine - 3) / 2f else 0f
                result[base + 4] = if (opponent >= 1) 1f else 0f
                result[base + 5] = if (opponent >= 2) 1f else 0f
                result[base + 6] = if (opponent >= 3) 1f else 0f
                result[base + 7] = if (opponent > 3) (opponent - 3) / 2f else 0f
            }
            result[192] = position.off(perspective) / 15f
            result[193] = position.off(perspective.opponent()) / 15f
            return result
        }
    }

    private val w1 = Array(hidden) { FloatArray(INPUTS) }
    private val b1 = FloatArray(hidden)
    private val w2 = Array(hidden) { FloatArray(hidden) }
    private val b2 = FloatArray(hidden)
    private val w3 = FloatArray(hidden)
    private var b3 = 0f

    init {
        val random = Random(seed)
        val limit1 = sqrt(6.0 / (INPUTS + hidden)).toFloat()
        val limit2 = sqrt(6.0 / (hidden * 2.0)).toFloat()
        val limit3 = sqrt(6.0 / (hidden + 1.0)).toFloat()
        for (i in 0 until hidden) {
            for (j in 0 until INPUTS) w1[i][j] = random.nextFloat(-limit1, limit1)
            for (j in 0 until hidden) w2[i][j] = random.nextFloat(-limit2, limit2)
            w3[i] = random.nextFloat(-limit3, limit3)
        }
    }

    /** Value in [-1, 1], from the perspective of the side to move. */
    fun value(position: Position, sideToMove: Side): Double =
        valueFeatures(encode(position, sideToMove))

    internal fun valueFeatures(input: FloatArray): Double {
        require(input.size == INPUTS)
        val first = FloatArray(hidden)
        for (i in 0 until hidden) {
            var sum = b1[i]
            for (j in 0 until INPUTS) sum += w1[i][j] * input[j]
            first[i] = max(0f, sum)
        }

        val second = FloatArray(hidden)
        for (i in 0 until hidden) {
            var sum = b2[i]
            for (j in 0 until hidden) sum += w2[i][j] * first[j]
            second[i] = max(0f, sum)
        }

        var output = b3
        for (i in 0 until hidden) output += w3[i] * second[i]
        return kotlin.math.tanh(output.toDouble())
    }
}
