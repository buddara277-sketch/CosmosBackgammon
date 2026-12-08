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
 * Используется ботом на уровне 6 (Orion128); при отсутствии модели включается экспертный fallback.
 */
internal class NeuralPositionEvaluator(
    private val hidden: Int = 128,
    seed: Int = 20261205,
    private val nardeAiCompatibleEncoding: Boolean = false
) : PositionValueEvaluator {
    companion object {
        const val INPUTS = 194
        const val DEFAULT_HIDDEN = 128

        /** Legacy Cosmos encoding. Its overflow flags are binary; keep it unchanged for old weights. */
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
                result[base + 3] = if (mine > 3) 1f else 0f
                result[base + 4] = if (opponent >= 1) 1f else 0f
                result[base + 5] = if (opponent >= 2) 1f else 0f
                result[base + 6] = if (opponent >= 3) 1f else 0f
                result[base + 7] = if (opponent > 3) 1f else 0f
            }
            result[192] = position.off(perspective) / 15f
            result[193] = position.off(perspective.opponent()) / 15f
            return result
        }

        /**
         * Exact 194-feature encoder used by NardeAI's raw MLP/transformer checkpoints.
         * Kept separate from encode() because existing Cosmos snapshots were trained
         * with binary overflow flags and must retain their original input semantics.
         */
        internal fun encodeNardeAiCompatible(position: Position, perspective: Side): FloatArray {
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

        internal fun deserialize(snapshot: String): NeuralPositionEvaluator {
            val lines = snapshot.trim().lines()
            val format = lines.firstOrNull()
            val useNardeAiEncoding = when (format) {
                "COSMOS_NARDE_MLP_V1" -> false
                "COSMOS_NARDE_MLP_NARDEAI_V1" -> true
                else -> error("Unknown model format")
            }
            val width = lines.getOrNull(1)?.toIntOrNull()
                ?: error("Missing hidden layer width")
            require(width in 1..512)
            val model = NeuralPositionEvaluator(
                hidden = width, seed = 0,
                nardeAiCompatibleEncoding = useNardeAiEncoding
            )
            var cursor = 2
            fun readVector(size: Int): FloatArray {
                val values = lines.getOrNull(cursor++)?.split(",")?.map { token ->
                    token.toFloatOrNull() ?: error("Invalid model number")
                } ?: error("Missing model vector")
                require(values.size == size) { "Invalid model vector size: expected $size, got ${values.size}" }
                require(values.all { it.isFinite() }) { "Model contains non-finite weights" }
                return values.toFloatArray()
            }
            for (i in 0 until width) model.w1[i] = readVector(INPUTS)
            val b1Values = readVector(width)
            for (i in 0 until width) model.b1[i] = b1Values[i]
            for (i in 0 until width) model.w2[i] = readVector(width)
            val b2Values = readVector(width)
            for (i in 0 until width) model.b2[i] = b2Values[i]
            val w3Values = readVector(width)
            for (i in 0 until width) model.w3[i] = w3Values[i]
            model.b3 = lines.getOrNull(cursor++)?.toFloatOrNull()
                ?: error("Missing output bias")
            require(model.b3.isFinite()) { "Model output bias is not finite" }
            require(cursor == lines.size) { "Unexpected trailing model data" }
            return model
        }

    }

    private val w1 = Array(hidden) { FloatArray(INPUTS) }
    private val b1 = FloatArray(hidden)
    private val w2 = Array(hidden) { FloatArray(hidden) }
    private val b2 = FloatArray(hidden)
    private val w3 = FloatArray(hidden)

    internal fun hiddenSize(): Int = hidden
    private var b3 = 0f

    init {
        val random = Random(seed)
        val limit1 = sqrt(6.0 / (INPUTS + hidden)).toFloat()
        val limit2 = sqrt(6.0 / (hidden * 2.0)).toFloat()
        val limit3 = sqrt(6.0 / (hidden + 1.0)).toFloat()
        for (i in 0 until hidden) {
            for (j in 0 until INPUTS) w1[i][j] = ((random.nextFloat() * 2f) - 1f) * limit1
            for (j in 0 until hidden) w2[i][j] = ((random.nextFloat() * 2f) - 1f) * limit2
            w3[i] = ((random.nextFloat() * 2f) - 1f) * limit3
        }
    }

    /** Encode a board using the exact feature convention of this checkpoint. */
    internal fun encodePosition(position: Position, perspective: Side): FloatArray =
        if (nardeAiCompatibleEncoding) {
            encodeNardeAiCompatible(position, perspective)
        } else {
            encode(position, perspective)
        }

    /** Value in [-1, 1], from the perspective of the side to move. */
    /** Silent inference path for deterministic diagnostics; avoids per-position PERF output. */
    internal fun diagnosticValue(position: Position, perspective: Side): Double = when {
        position.off(perspective) >= 15 -> 1.0
        position.off(perspective.opponent()) >= 15 -> -1.0
        else -> valueFeatures(encodePosition(position, perspective))
    }

    override fun value(position: Position, sideToMove: Side): Double {
        val startedAt = System.nanoTime()
        try {
            return diagnosticValue(position, sideToMove)
        } finally {
            println("PERF NeuralPositionEvaluator.value ns=${System.nanoTime() - startedAt}")
        }
    }

    internal fun valueFeatures(input: FloatArray): Double =
        forward(input).value.toDouble()

    /**
     * Один шаг supervised/TD-обучения MLP. Target находится в [-1, 1].
     * Вызывается только экспериментальным trainer; игровая логика не меняется.
     */
    internal fun trainFeatures(input: FloatArray, target: Double, learningRate: Double): Double {
        require(input.size == INPUTS)
        require(target in -1.0..1.0)
        require(learningRate > 0.0)

        val pass = forward(input)
        val prediction = pass.value.toDouble()
        val outputDelta = (prediction - target).toFloat() * (1f - pass.value * pass.value)

        val secondDelta = FloatArray(hidden)
        for (i in 0 until hidden) {
            secondDelta[i] = outputDelta * w3[i] *
                if (pass.second[i] > 0f) 1f else 0f
        }

        val firstDelta = FloatArray(hidden)
        for (i in 0 until hidden) {
            var propagated = 0f
            for (j in 0 until hidden) propagated += secondDelta[j] * w2[j][i]
            firstDelta[i] = propagated * if (pass.first[i] > 0f) 1f else 0f
        }

        val rate = learningRate.toFloat()
        for (i in 0 until hidden) {
            w3[i] -= rate * outputDelta * pass.second[i]
            for (j in 0 until hidden) {
                w2[i][j] -= rate * secondDelta[i] * pass.first[j]
            }
            b2[i] -= rate * secondDelta[i]
        }
        for (i in 0 until hidden) {
            for (j in 0 until INPUTS) {
                w1[i][j] -= rate * firstDelta[i] * input[j]
            }
            b1[i] -= rate * firstDelta[i]
        }
        b3 -= rate * outputDelta
        return (prediction - target) * (prediction - target)
    }

    /** Text snapshot for later export as an Android asset. */
    internal fun serialize(): String = buildString {
        appendLine(if (nardeAiCompatibleEncoding) "COSMOS_NARDE_MLP_NARDEAI_V1" else "COSMOS_NARDE_MLP_V1")
        appendLine(hidden)
        for (row in w1) appendLine(row.joinToString(","))
        appendLine(b1.joinToString(","))
        for (row in w2) appendLine(row.joinToString(","))
        appendLine(b2.joinToString(","))
        appendLine(w3.joinToString(","))
        appendLine(b3)
    }

    private data class ForwardPass(
        val first: FloatArray,
        val second: FloatArray,
        val value: Float
    )

    private fun forward(input: FloatArray): ForwardPass {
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
        return ForwardPass(first, second, kotlin.math.tanh(output))
    }


}
