package ru.cosmosa27.backgammon

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Residual value network for long narde.
 *
 * V3 input: 24 points × 8 unary checker-count flags + 2 off-counts + 9 global features = 203.
 * Legacy V1 and residual V2 checkpoints are migrated without discarding their learned weights.
 */
internal class NeuralPositionEvaluator(
    private val hidden: Int = DEFAULT_HIDDEN,
    seed: Int = 20261205
) {
    companion object {
        const val INPUTS = 203
        private const val V2_INPUTS = 202
        const val DEFAULT_HIDDEN = 128
        private const val LEGACY_INPUTS = 194
        private const val RESIDUAL_SCALE = 0.35f
        private const val HUBER_DELTA = 0.20f

        fun encode(position: Position, perspective: Side, sideToMove: Side = perspective): FloatArray {
            val result = FloatArray(INPUTS)
            var ownPips = 0
            var enemyPips = 0
            var ownHome = 0
            var enemyHome = 0
            var ownMade = 0
            var enemyMade = 0
            var ownMin = 24
            var ownMax = -1
            var enemyMin = 24
            var enemyMax = -1

            for (point in 0 until 24) {
                val progress = perspective.progress(point)
                val canonical = 23 - progress
                val signed = position.points[point] * perspective.sign
                val mine = max(0, signed)
                val opponent = max(0, -signed)
                val base = canonical * 8
                result[base] = if (mine >= 1) 1f else 0f
                result[base + 1] = if (mine >= 2) 1f else 0f
                result[base + 2] = if (mine >= 3) 1f else 0f
                result[base + 3] = if (mine >= 4) 1f else 0f
                result[base + 4] = if (opponent >= 1) 1f else 0f
                result[base + 5] = if (opponent >= 2) 1f else 0f
                result[base + 6] = if (opponent >= 3) 1f else 0f
                result[base + 7] = if (opponent >= 4) 1f else 0f

                ownPips += mine * (24 - progress)
                enemyPips += opponent * (24 - perspective.opponent().progress(point))
                if (progress >= 18) ownHome += mine
                if (perspective.opponent().progress(point) >= 18) enemyHome += opponent
                if (mine >= 2) ownMade++
                if (opponent >= 2) enemyMade++
                if (mine > 0) {
                    ownMin = min(ownMin, progress)
                    ownMax = max(ownMax, progress)
                }
                if (opponent > 0) {
                    enemyMin = min(enemyMin, progress)
                    enemyMax = max(enemyMax, progress)
                }
            }

            result[192] = position.off(perspective) / 15f
            result[193] = position.off(perspective.opponent()) / 15f

            // Global channels: normalized tempo, race/contact and home-field structure.
            result[194] = ((enemyPips - ownPips).toFloat() / 360f).coerceIn(-1f, 1f)
            result[195] = (ownPips / 360f).coerceIn(0f, 1f)
            result[196] = (enemyPips / 360f).coerceIn(0f, 1f)
            result[197] = ownHome / 15f
            result[198] = enemyHome / 15f
            result[199] = ownMade / 12f
            result[200] = enemyMade / 12f
            val contact = ownMax >= 0 && enemyMax >= 0 && ownMin <= enemyMax && enemyMin <= ownMax
            result[201] = if (contact) 1f else 0f
            result[202] = if (sideToMove == perspective) 1f else 0f
            return result
        }

        internal fun deserialize(snapshot: String, preserveLegacyBehavior: Boolean = false): NeuralPositionEvaluator {
            val lines = snapshot.trim().lines()
            val version = lines.firstOrNull() ?: error("Empty model")
            require(version in setOf("COSMOS_NARDE_MLP_V1", "COSMOS_NARDE_MLP_V2", "COSMOS_NARDE_MLP_V3")) {
                "Unknown model format: $version"
            }
            val legacy = version == "COSMOS_NARDE_MLP_V1"
            val inputWidth = when (version) {
                "COSMOS_NARDE_MLP_V1" -> LEGACY_INPUTS
                "COSMOS_NARDE_MLP_V2" -> V2_INPUTS
                else -> INPUTS
            }
            val oldWidth = lines.getOrNull(1)?.toIntOrNull() ?: error("Missing hidden layer width")
            require(oldWidth in 1..512)
            val model = NeuralPositionEvaluator(hidden = if (legacy && !preserveLegacyBehavior) DEFAULT_HIDDEN else oldWidth, seed = 0)
            if (legacy && preserveLegacyBehavior) model.legacyMode = true
            var cursor = 2
            fun readVector(size: Int): FloatArray {
                val values = lines.getOrNull(cursor++)?.split(",")?.map { it.toFloat() }
                    ?: error("Missing model vector")
                require(values.size == size) { "Expected $size weights, got ${values.size}" }
                return values.toFloatArray()
            }
            if (legacy) {
                val oldW1 = Array(oldWidth) { readVector(LEGACY_INPUTS) }
                val oldB1 = readVector(oldWidth)
                val oldW2 = Array(oldWidth) { readVector(oldWidth) }
                val oldB2 = readVector(oldWidth)
                val oldW3 = readVector(oldWidth)
                val oldB3 = lines.getOrNull(cursor)?.toFloatOrNull() ?: error("Missing output bias")
                val copy = min(oldWidth, model.hidden)
                // Preserve the old function exactly at migration time while allowing new
                // hidden units to learn: old-to-new connections are zero, new output weights
                // start at zero, but new units retain their random incoming weights.
                for (i in 0 until copy) {
                    model.w1[i].fill(0f)
                    oldW1[i].copyInto(model.w1[i], endIndex = LEGACY_INPUTS)
                    model.b1[i] = oldB1[i]
                    model.w2[i].fill(0f)
                    for (j in 0 until copy) model.w2[i][j] = oldW2[i][j]
                    model.b2[i] = oldB2[i]
                    model.w3[i] = oldW3[i]
                }
                for (i in copy until model.hidden) model.w3[i] = 0f
                model.b3 = oldB3
            } else {
                for (i in 0 until model.hidden) {
                    val oldWeights = readVector(inputWidth)
                    model.w1[i].fill(0f)
                    oldWeights.copyInto(model.w1[i], endIndex = inputWidth)
                }
                readVector(model.hidden).copyInto(model.b1)
                for (i in 0 until model.hidden) model.w2[i] = readVector(model.hidden)
                readVector(model.hidden).copyInto(model.b2)
                readVector(model.hidden).copyInto(model.w3)
                model.b3 = lines.getOrNull(cursor)?.toFloatOrNull() ?: error("Missing output bias")
            }
            return model
        }
    }

    internal fun hiddenSizeForTest(): Int = hidden

    private var legacyMode = false
    private val w1 = Array(hidden) { FloatArray(INPUTS) }
    private val b1 = FloatArray(hidden)
    private val w2 = Array(hidden) { FloatArray(hidden) }
    private val b2 = FloatArray(hidden)
    private val w3 = FloatArray(hidden)
    private var b3 = 0f

    init {
        require(hidden in 1..512)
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

    fun value(position: Position, sideToMove: Side): Double =
        valueFeatures(encode(position, sideToMove, sideToMove))

    fun value(position: Position, perspective: Side, sideToMove: Side): Double =
        valueFeatures(encode(position, perspective, sideToMove))

    internal fun valueFeatures(input: FloatArray): Double {
        val pass = forward(input)
        if (legacyMode) return pass.value.toDouble()
        return (baseValue(input) + RESIDUAL_SCALE * pass.value).coerceIn(-1f, 1f).toDouble()
    }

    /** Huber regression on a residual over a hand-built, bounded position baseline. */
    internal fun trainFeatures(
        input: FloatArray,
        target: Double,
        learningRate: Double,
        weightDecay: Double = 0.00001
    ): Double {
        require(!legacyMode) { "Legacy control networks are inference-only" }
        require(input.size == INPUTS)
        require(target in -1.0..1.0)
        require(learningRate > 0.0)
        val pass = forward(input)
        val baseline = baseValue(input)
        val prediction = (baseline + RESIDUAL_SCALE * pass.value).coerceIn(-1f, 1f)
        val error = prediction - target.toFloat()
        val absError = abs(error)
        val loss = if (absError <= HUBER_DELTA) 0.5 * error * error
            else HUBER_DELTA * (absError - 0.5 * HUBER_DELTA)
        if (prediction <= -1f || prediction >= 1f) return loss.toDouble()

        val huberGradient = if (absError <= HUBER_DELTA) error else HUBER_DELTA * kotlin.math.sign(error)
        val outputDelta = huberGradient * RESIDUAL_SCALE * (1f - pass.value * pass.value)
        val secondDelta = FloatArray(hidden)
        for (i in 0 until hidden) {
            secondDelta[i] = outputDelta * w3[i] * if (pass.second[i] > 0f) 1f else 0f
        }
        val firstDelta = FloatArray(hidden)
        for (i in 0 until hidden) {
            var propagated = 0f
            for (j in 0 until hidden) propagated += secondDelta[j] * w2[j][i]
            firstDelta[i] = propagated * if (pass.first[i] > 0f) 1f else 0f
        }

        val rate = learningRate.toFloat()
        for (i in 0 until hidden) {
            w3[i] -= rate * (outputDelta * pass.second[i] + weightDecay.toFloat() * w3[i])
            for (j in 0 until hidden) {
                w2[i][j] -= rate * (secondDelta[i] * pass.first[j] + weightDecay.toFloat() * w2[i][j])
            }
            b2[i] -= rate * secondDelta[i]
        }
        for (i in 0 until hidden) {
            for (j in 0 until INPUTS) {
                w1[i][j] -= rate * (firstDelta[i] * input[j] + weightDecay.toFloat() * w1[i][j])
            }
            b1[i] -= rate * firstDelta[i]
        }
        b3 -= rate * outputDelta
        return loss.toDouble()
    }


    /** True mini-batch Huber update with averaged gradients and weight decay. */
    internal fun trainBatch(
        samples: List<Pair<FloatArray, Double>>,
        learningRate: Double,
        weightDecay: Double = 0.00001
    ): Double {
        require(!legacyMode) { "Legacy control networks are inference-only" }
        require(samples.isNotEmpty() && learningRate > 0.0)
        val gradW1 = Array(hidden) { FloatArray(INPUTS) }
        val gradB1 = FloatArray(hidden)
        val gradW2 = Array(hidden) { FloatArray(hidden) }
        val gradB2 = FloatArray(hidden)
        val gradW3 = FloatArray(hidden)
        var gradB3 = 0f
        var totalLoss = 0.0

        for ((input, target) in samples) {
            require(input.size == INPUTS && target in -1.0..1.0)
            val pass = forward(input)
            val prediction = (baseValue(input) + RESIDUAL_SCALE * pass.value).coerceIn(-1f, 1f)
            val error = prediction - target.toFloat()
            val magnitude = abs(error)
            totalLoss += if (magnitude <= HUBER_DELTA) 0.5 * error * error
                else HUBER_DELTA * (magnitude - 0.5 * HUBER_DELTA)
            if (prediction <= -1f || prediction >= 1f) continue

            val huber = if (magnitude <= HUBER_DELTA) error
                else HUBER_DELTA * kotlin.math.sign(error)
            val outputDelta = huber * RESIDUAL_SCALE * (1f - pass.value * pass.value)
            val secondDelta = FloatArray(hidden)
            for (i in 0 until hidden) {
                secondDelta[i] = outputDelta * w3[i] * if (pass.second[i] > 0f) 1f else 0f
                gradW3[i] += outputDelta * pass.second[i]
                gradB2[i] += secondDelta[i]
                for (j in 0 until hidden) gradW2[i][j] += secondDelta[i] * pass.first[j]
            }
            gradB3 += outputDelta
            val firstDelta = FloatArray(hidden)
            for (i in 0 until hidden) {
                var propagated = 0f
                for (j in 0 until hidden) propagated += secondDelta[j] * w2[j][i]
                firstDelta[i] = propagated * if (pass.first[i] > 0f) 1f else 0f
                gradB1[i] += firstDelta[i]
                for (j in 0 until INPUTS) gradW1[i][j] += firstDelta[i] * input[j]
            }
        }

        val scale = (learningRate / samples.size).toFloat()
        val decay = weightDecay.toFloat()
        for (i in 0 until hidden) {
            w3[i] -= scale * (gradW3[i] + decay * w3[i])
            b2[i] -= scale * gradB2[i]
            b1[i] -= scale * gradB1[i]
            for (j in 0 until hidden) {
                w2[i][j] -= scale * (gradW2[i][j] + decay * w2[i][j])
            }
            for (j in 0 until INPUTS) {
                w1[i][j] -= scale * (gradW1[i][j] + decay * w1[i][j])
            }
        }
        b3 -= scale * gradB3
        return totalLoss / samples.size
    }

    internal fun serialize(): String = buildString {
        appendLine("COSMOS_NARDE_MLP_V3")
        appendLine(hidden)
        for (row in w1) appendLine(row.joinToString(","))
        appendLine(b1.joinToString(","))
        for (row in w2) appendLine(row.joinToString(","))
        appendLine(b2.joinToString(","))
        appendLine(w3.joinToString(","))
        appendLine(b3)
    }

    private data class ForwardPass(val first: FloatArray, val second: FloatArray, val value: Float)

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

    /** Fast race/structure baseline; MLP learns only the correction to this score. */
    private fun baseValue(input: FloatArray): Float {
        val pipAdvantage = input[194]
        val homeAdvantage = input[197] - input[198]
        val madeAdvantage = input[199] - input[200]
        val raceSignal = if (input[201] < 0.5f) 1f else 0.45f
        return ((0.72f * pipAdvantage + 0.18f * homeAdvantage +
            0.10f * madeAdvantage) * raceSignal).coerceIn(-0.82f, 0.82f)
    }
}
