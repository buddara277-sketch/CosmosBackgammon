package ru.cosmosa27.backgammon

import kotlin.math.exp
import kotlin.math.max

/**
 * Inference adapter for Alice's 64-64 ensemble snapshot.
 *
 * Format: COSMOS_NARDE_MLP_V2 / 64 / SIGMOID_LOGIT.
 * The 194 inputs use the same legacy Cosmos feature encoding as NeuralValueNetworkV2.
 */
internal class AliceEnsembleEvaluator private constructor(
    private val width: Int,
    private val w1: Array<FloatArray>,
    private val b1: FloatArray,
    private val w2: Array<FloatArray>,
    private val b2: FloatArray,
    private val w3: FloatArray,
    private val b3: Float
) : PositionValueEvaluator {

    companion object {
        private const val INPUTS = 194
        private const val FORMAT = "COSMOS_NARDE_MLP_V2"
        private const val OUTPUT = "SIGMOID_LOGIT"

        fun deserialize(snapshot: String): AliceEnsembleEvaluator {
            val lines = snapshot.trim().lines()
            require(lines.size >= 4) { "Alice model is incomplete" }
            require(lines[0] == FORMAT) { "Unsupported Alice model format: ${lines[0]}" }
            val width = lines[1].toIntOrNull() ?: error("Missing Alice hidden width")
            require(width == 64) { "Alice ensemble expects width 64, got $width" }
            require(lines[2] == OUTPUT) { "Unsupported Alice output: ${lines[2]}" }

            var cursor = 3
            fun readVector(size: Int): FloatArray {
                val line = lines.getOrNull(cursor++) ?: error("Missing Alice model vector")
                val values = line.split(",").map { token ->
                    token.trim().toFloatOrNull() ?: error("Invalid Alice model number")
                }
                require(values.size == size) {
                    "Alice model vector has ${values.size} values; expected $size"
                }
                require(values.all { it.isFinite() }) { "Alice model contains non-finite weights" }
                return values.toFloatArray()
            }

            val w1 = Array(width) { readVector(INPUTS) }
            val b1 = readVector(width)
            val w2 = Array(width) { readVector(width) }
            val b2 = readVector(width)
            val w3 = readVector(width)
            val b3 = lines.getOrNull(cursor++)?.toFloatOrNull()
                ?: error("Missing Alice output bias")
            require(b3.isFinite()) { "Alice output bias is not finite" }
            require(cursor == lines.size) { "Unexpected trailing data in Alice model" }

            return AliceEnsembleEvaluator(width, w1, b1, w2, b2, w3, b3)
        }
    }


    /**
     * Creates an independent trainable V1 snapshot without mutating Alice64.
     * Since 2*sigmoid(x)-1 == tanh(x/2), halving the output layer preserves
     * Alice64's predictions exactly while allowing NeuralPositionEvaluator to
     * update the copied weights.
     */
    internal fun toTrainableSnapshot(): String = buildString {
        appendLine("COSMOS_NARDE_MLP_V1")
        appendLine(width)
        for (row in w1) appendLine(row.joinToString(","))
        appendLine(b1.joinToString(","))
        for (row in w2) appendLine(row.joinToString(","))
        appendLine(b2.joinToString(","))
        appendLine(w3.joinToString(",") { (it / 2f).toString() })
        appendLine(b3 / 2f)
    }

    /** Silent inference path for deterministic diagnostics; avoids per-position PERF output. */
    internal fun diagnosticValue(position: Position, perspective: Side): Double =
        diagnosticValueFromInput(NeuralPositionEvaluator.encode(position, perspective))

    /** Runs the exact Alice forward pass against an explicitly supplied 194-feature vector. */
    internal fun diagnosticValueFromInput(input: FloatArray): Double {
        require(input.size == INPUTS) { "Alice expects $INPUTS input features, got ${input.size}" }
        val first = FloatArray(width)
        for (i in 0 until width) {
            var sum = b1[i]
            for (j in 0 until INPUTS) sum += w1[i][j] * input[j]
            first[i] = max(0f, sum)
        }

        val second = FloatArray(width)
        for (i in 0 until width) {
            var sum = b2[i]
            for (j in 0 until width) sum += w2[i][j] * first[j]
            second[i] = max(0f, sum)
        }

        var logit = b3
        for (i in 0 until width) logit += w3[i] * second[i]
        val probability = if (logit >= 0f) {
            1.0 / (1.0 + exp(-logit.toDouble()))
        } else {
            val e = exp(logit.toDouble())
            e / (1.0 + e)
        }
        return 2.0 * probability - 1.0
    }

    override fun value(position: Position, sideToMove: Side): Double {
        val startedAt = System.nanoTime()
        try {
            return diagnosticValue(position, sideToMove)
        } finally {
            println("PERF AliceEnsembleEvaluator.value ns=${System.nanoTime() - startedAt}")
        }
    }
}
