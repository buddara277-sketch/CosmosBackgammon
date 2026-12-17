package ru.cosmosa27.backgammon

import kotlin.math.exp
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Независимая модель V2: 194 -> 128 -> 128 -> 1.
 * Вход использует NardeAI-compatible encoder; выход — logit вероятности победы стороны.
 * Adam и его состояние сохраняются в checkpoint; старая V1-модель не изменяется.
 */
internal class NeuralValueNetworkV2 private constructor(
    private val hidden: Int,
    seed: Int,
    private var optimizerStep: Long,
    private var scheduleTotalSteps: Long,
    private val inputSize: Int = INPUTS,
    private var strategicInputOptimizerStep: Long = 0L,
    private val legacyStrategicAdamCorrection: Boolean = false
) : PositionValueEvaluator {
    companion object {
        const val INPUTS = 194
        const val STRATEGIC_INPUTS = INPUTS + StrategicPositionFeatures.COUNT
        const val HIDDEN = 128
        private const val MAGIC = "COSMOS_NARDE_MLP_V2_NARDEAI"
        private const val STRATEGIC_MAGIC_V3 = "COSMOS_NARDE_MLP_V3_STRATEGIC"
        private const val STRATEGIC_MAGIC_V4 = "COSMOS_NARDE_MLP_V4_STRATEGIC"

        fun create(seed: Int = 20261207): NeuralValueNetworkV2 =
            NeuralValueNetworkV2(HIDDEN, seed, 0L, 0L)

        fun createStrategic(seed: Int = 20261207): NeuralValueNetworkV2 =
            NeuralValueNetworkV2(HIDDEN, seed, 0L, 0L, STRATEGIC_INPUTS, 0L, false)

        /**
         * Imports the production Orion128 NardeAI-compatible checkpoint.
         * Orion emits tanh(z) in [-1,1]; V2 emits sigmoid(logit) in [0,1].
         * Since sigmoid(2z) == (tanh(z)+1)/2, only the output layer is doubled.
         */
        internal data class Initialization(
            val model: NeuralValueNetworkV2,
            val importedOrion: Boolean,
            val diagnostic: String
        )

        /**
         * Verifies the transferred network against the production Orion evaluator.
         * Any parse, encoder, or numerical mismatch safely falls back to seeded random weights.
         */
        fun fromOrionSnapshotOrRandom(snapshot: String, seed: Int): Initialization {
            return try {
                val orion = NeuralPositionEvaluator.deserialize(snapshot)
                val model = fromOrionSnapshot(snapshot)
                val random = Random(seed)
                val positions = ArrayList<Position>(257)
                positions += Position.initial()
                repeat(256) {
                    val points = MutableList(24) { 0 }
                    val order = (0 until 24).shuffled(random)
                    for (index in 0 until 12) {
                        points[order[index]] = if (index < 3) 2 else 1
                        points[order[index + 12]] = -(if (index < 3) 2 else 1)
                    }
                    positions += Position(points, whiteOff = 0, blackOff = 0)
                }
                for (position in positions) {
                    for (side in Side.values()) {
                        val expected = (orion.value(position, side) + 1.0) / 2.0
                        val actual = model.probability(position, side)
                        require(kotlin.math.abs(actual - expected) < 1e-5) {
                            "Orion transfer equivalence failed: expected=$expected actual=$actual"
                        }
                    }
                }
                Initialization(model, true, "Orion128 transfer verified on ${positions.size * 2} evaluations")
            } catch (error: Exception) {
                Initialization(
                    create(seed),
                    false,
                    "Orion128 transfer rejected; seeded random initialization used: ${error.message}"
                )
            }
        }

        fun fromOrionSnapshot(snapshot: String): NeuralValueNetworkV2 {
            val lines = snapshot.trim().lines()
            require(lines.firstOrNull() == "COSMOS_NARDE_MLP_NARDEAI_V1") {
                "Orion checkpoint must use NardeAI-compatible encoding"
            }
            require(lines.getOrNull(1)?.toIntOrNull() == HIDDEN) {
                "Orion checkpoint must have 128 hidden units"
            }
            val model = NeuralValueNetworkV2(HIDDEN, 0, 0L, 0L)
            var cursor = 2
            fun vector(size: Int): FloatArray {
                val values = lines.getOrNull(cursor++)?.split(",")?.map {
                    it.toFloatOrNull() ?: error("Invalid Orion weight")
                } ?: error("Missing Orion weight vector")
                require(values.size == size && values.all { it.isFinite() }) {
                    "Invalid Orion weight vector size or value"
                }
                return values.toFloatArray()
            }
            for (i in 0 until HIDDEN) model.w1[i] = vector(INPUTS)
            model.b1 = vector(HIDDEN)
            for (i in 0 until HIDDEN) model.w2[i] = vector(HIDDEN)
            model.b2 = vector(HIDDEN)
            model.w3 = vector(HIDDEN).also { values ->
                for (i in values.indices) values[i] *= 2f
            }
            model.b3 = (lines.getOrNull(cursor++)?.toFloatOrNull()
                ?: error("Missing Orion output bias")) * 2f
            require(model.b3.isFinite() && cursor == lines.size) {
                "Invalid Orion output bias or trailing data"
            }
            return model
        }

        fun deserialize(snapshot: String): NeuralValueNetworkV2 {
            val lines = snapshot.trim().lines()
            val format = lines.firstOrNull()
            val inputSize = when (format) {
                MAGIC -> INPUTS
                STRATEGIC_MAGIC_V3, STRATEGIC_MAGIC_V4 -> STRATEGIC_INPUTS
                else -> error("Unsupported V2/V3/V4 model format: $format")
            }
            require(lines.getOrNull(1) == "$inputSize,128,128,1") { "Unexpected model architecture" }
            val step = lines.getOrNull(2)?.toLongOrNull() ?: error("Missing Adam step")
            val scheduleTotal = lines.getOrNull(3)?.toLongOrNull() ?: error("Missing LR schedule length")
            require(step >= 0L && scheduleTotal >= 0L) { "Invalid optimizer metadata" }
            var cursor = 4
            val legacyStrategic = format == STRATEGIC_MAGIC_V3
            val strategicInputStep = when (format) {
                STRATEGIC_MAGIC_V4 -> lines.getOrNull(cursor++)?.toLongOrNull()
                    ?: error("Missing strategic-input Adam step")
                STRATEGIC_MAGIC_V3 -> step // Preserve the original V3 global-step correction on legacy checkpoints.
                else -> 0L
            }
            require(strategicInputStep >= 0L) { "Invalid strategic-input optimizer metadata" }
            val model = NeuralValueNetworkV2(
                HIDDEN, 0, step, scheduleTotal, inputSize, strategicInputStep, legacyStrategic
            )
            fun vector(size: Int): FloatArray {
                val values = lines.getOrNull(cursor++)?.split(",")?.map { token ->
                    token.toFloatOrNull() ?: error("Invalid model number at line " + cursor)
                } ?: error("Missing vector at line " + cursor)
                require(values.size == size) { "Invalid vector size at line " + cursor }
                require(values.all { it.isFinite() }) { "Non-finite model value at line " + cursor }
                return values.toFloatArray()
            }
            fun matrix(rows: Array<FloatArray>) {
                for (i in rows.indices) rows[i] = vector(rows[i].size)
            }
            matrix(model.w1)
            model.b1 = vector(HIDDEN)
            matrix(model.w2)
            model.b2 = vector(HIDDEN)
            model.w3 = vector(HIDDEN)
            model.b3 = vector(1)[0]
            matrix(model.mw1)
            model.mb1 = vector(HIDDEN)
            matrix(model.mw2)
            model.mb2 = vector(HIDDEN)
            model.mw3 = vector(HIDDEN)
            model.mb3 = vector(1)[0]
            matrix(model.vw1)
            model.vb1 = vector(HIDDEN)
            matrix(model.vw2)
            model.vb2 = vector(HIDDEN)
            model.vw3 = vector(HIDDEN)
            model.vb3 = vector(1)[0]
            require(cursor == lines.size) { "Unexpected trailing model data" }
            return model
        }

        fun cosineLearningRate(base: Double, step: Long, totalSteps: Long): Double {
            require(base > 0.0 && totalSteps > 0L)
            val progress = (step.toDouble() / totalSteps.toDouble()).coerceIn(0.0, 1.0)
            return base * 0.5 * (1.0 + kotlin.math.cos(Math.PI * progress))
        }
    }

    private val w1 = Array(hidden) { FloatArray(inputSize) }
    private var b1 = FloatArray(hidden)
    private val w2 = Array(hidden) { FloatArray(hidden) }
    private var b2 = FloatArray(hidden)
    private var w3 = FloatArray(hidden)
    private var b3 = 0f

    private val mw1 = Array(hidden) { FloatArray(inputSize) }
    private var mb1 = FloatArray(hidden)
    private val mw2 = Array(hidden) { FloatArray(hidden) }
    private var mb2 = FloatArray(hidden)
    private var mw3 = FloatArray(hidden)
    private var mb3 = 0f
    private val vw1 = Array(hidden) { FloatArray(inputSize) }
    private var vb1 = FloatArray(hidden)
    private val vw2 = Array(hidden) { FloatArray(hidden) }
    private var vb2 = FloatArray(hidden)
    private var vw3 = FloatArray(hidden)
    private var vb3 = 0f

    init {
        val random = Random(seed)
        val firstLimit = sqrt(2.0 / inputSize).toFloat()
        val secondLimit = sqrt(2.0 / hidden).toFloat()
        val outputLimit = sqrt(1.0 / hidden).toFloat()
        for (i in 0 until hidden) {
            for (j in 0 until inputSize) w1[i][j] = gaussian(random) * firstLimit
            for (j in 0 until hidden) w2[i][j] = gaussian(random) * secondLimit
            w3[i] = gaussian(random) * outputLimit
        }
    }

    internal data class LayerDrift(val relativeNorm: Double, val cosineSimilarity: Double)
    internal fun driftFrom(reference: NeuralValueNetworkV2): List<LayerDrift> {
        fun layer(current: List<Float>, base: List<Float>): LayerDrift {
            var delta2 = 0.0; var base2 = 0.0; var dot = 0.0
            for (i in current.indices) {
                val a = current[i].toDouble(); val b = base[i].toDouble()
                val d = a - b
                delta2 += d*d; base2 += b*b; dot += a*b
            }
            val norm = kotlin.math.sqrt(base2)
            val cosine = if (norm == 0.0) 1.0 else dot / (kotlin.math.sqrt(current.sumOf { it.toDouble()*it.toDouble() }) * norm).coerceAtLeast(1e-300)
            return LayerDrift(kotlin.math.sqrt(delta2) / norm.coerceAtLeast(1e-300), cosine)
        }
        fun flatten(rows: Array<FloatArray>) = rows.flatMap { it.toList() }
        return listOf(
            layer(flatten(w1) + b1.toList(), flatten(reference.w1) + reference.b1.toList()),
            layer(flatten(w2) + b2.toList(), flatten(reference.w2) + reference.b2.toList()),
            layer(w3.toList() + b3, reference.w3.toList() + reference.b3)
        )
    }

    internal val inputFeatureCount: Int get() = inputSize
    internal val optimizerUpdates: Long get() = optimizerStep
    internal val strategicInputUpdates: Long get() =
        if (inputSize == STRATEGIC_INPUTS) strategicInputOptimizerStep else 0L

    /** L2 norm of the twelve added input columns; zero before strategic fine-tuning. */
    internal fun strategicInputWeightNorm(): Double {
        if (inputSize != STRATEGIC_INPUTS) return 0.0
        var sum = 0.0
        for (row in w1) {
            for (index in INPUTS until STRATEGIC_INPUTS) {
                val weight = row[index].toDouble()
                sum += weight * weight
            }
        }
        return sqrt(sum)
    }
    internal val scheduledUpdates: Long get() = scheduleTotalSteps

    internal fun setScheduleTotalSteps(total: Long) {
        require(total >= optimizerStep)
        scheduleTotalSteps = total
    }

    internal data class TrainStats(
        val loss: Double,
        val probability: Double,
        val gradNorm1: Double,
        val gradNorm2: Double,
        val gradNorm3: Double
    )

    private data class Pass(
        val first: FloatArray,
        val second: FloatArray,
        val logit: Float
    )

    fun probability(position: Position, perspective: Side): Double =
        probabilityFeatures(encode(position, perspective))

    internal fun encode(position: Position, perspective: Side): FloatArray {
        val base = NeuralPositionEvaluator.encodeNardeAiCompatible(position, perspective)
        if (inputSize == INPUTS) return base
        require(inputSize == STRATEGIC_INPUTS) { "Unsupported input feature count: $inputSize" }
        return base + StrategicPositionFeatures.encode(position, perspective)
    }

    /** Upgrade a frozen 194-input checkpoint without changing its current predictions. */
    internal fun withStrategicFeatures(): NeuralValueNetworkV2 {
        if (inputSize == STRATEGIC_INPUTS) return this
        require(inputSize == INPUTS) { "Only the native 194-input model can be upgraded" }
        // The 12 new columns have zero Adam moments and therefore need their own
        // bias-correction clock. Existing 194-input weights retain their moments
        // and the original global optimizer clock.
        val upgraded = NeuralValueNetworkV2(
            HIDDEN, 0, optimizerStep, scheduleTotalSteps, STRATEGIC_INPUTS, 0L, false
        )
        fun copyRows(source: Array<FloatArray>, target: Array<FloatArray>) {
            for (i in source.indices) {
                source[i].copyInto(target[i], endIndex = INPUTS)
                target[i].fill(0f, INPUTS, STRATEGIC_INPUTS)
            }
        }
        copyRows(w1, upgraded.w1); b1.copyInto(upgraded.b1)
        copyRows(mw1, upgraded.mw1); mb1.copyInto(upgraded.mb1)
        copyRows(vw1, upgraded.vw1); vb1.copyInto(upgraded.vb1)
        for (i in 0 until hidden) {
            w2[i].copyInto(upgraded.w2[i]); mw2[i].copyInto(upgraded.mw2[i]); vw2[i].copyInto(upgraded.vw2[i])
        }
        b2.copyInto(upgraded.b2); mb2.copyInto(upgraded.mb2); vb2.copyInto(upgraded.vb2)
        w3.copyInto(upgraded.w3); mw3.copyInto(upgraded.mw3); vw3.copyInto(upgraded.vw3)
        upgraded.b3 = b3; upgraded.mb3 = mb3; upgraded.vb3 = vb3
        return upgraded
    }

    /** Shared evaluator contract: converts win probability [0, 1] to value [-1, 1]. */
    override fun value(position: Position, sideToMove: Side): Double =
        2.0 * probability(position, sideToMove) - 1.0

    fun probabilityFeatures(input: FloatArray): Double = sigmoid(forward(input).logit.toDouble())

    fun trainFeatures(input: FloatArray, target: Double, learningRate: Double): TrainStats {
        require(input.size == inputSize)
        require(target in 0.0..1.0)
        require(learningRate > 0.0 && learningRate.isFinite())

        val pass = forward(input)
        val probability = sigmoid(pass.logit.toDouble())
        val outputDelta = (probability - target).toFloat()

        val secondDelta = FloatArray(hidden)
        var norm3Squared = outputDelta * outputDelta
        for (i in 0 until hidden) {
            secondDelta[i] = outputDelta * w3[i] *
                if (pass.second[i] > 0f) 1f else 0f
            norm3Squared += (outputDelta * pass.second[i]) * (outputDelta * pass.second[i])
        }

        val firstDelta = FloatArray(hidden)
        var norm2Squared = 0f
        for (i in 0 until hidden) {
            var propagated = 0f
            for (j in 0 until hidden) propagated += secondDelta[j] * w2[j][i]
            firstDelta[i] = propagated * if (pass.first[i] > 0f) 1f else 0f
            norm2Squared += secondDelta[i] * secondDelta[i]
            for (j in 0 until hidden) {
                val g = secondDelta[i] * pass.first[j]
                norm2Squared += g * g
            }
        }

        var norm1Squared = 0f
        for (i in 0 until hidden) {
            norm1Squared += firstDelta[i] * firstDelta[i]
            for (j in 0 until inputSize) {
                val g = firstDelta[i] * input[j]
                norm1Squared += g * g
            }
        }

        optimizerStep++
        val correction1 = 1.0 - 0.9.pow(optimizerStep)
        val correction2 = 1.0 - 0.999.pow(optimizerStep)
        if (inputSize == STRATEGIC_INPUTS) {
            strategicInputOptimizerStep++
        }
        val strategicStep = if (legacyStrategicAdamCorrection) optimizerStep
            else strategicInputOptimizerStep
        val strategicCorrection1 = 1.0 - 0.9.pow(strategicStep)
        val strategicCorrection2 = 1.0 - 0.999.pow(strategicStep)
        val rate = learningRate.toFloat()

        for (i in 0 until hidden) {
            adam(w3, mw3, vw3, i, outputDelta * pass.second[i], rate, correction1, correction2)
            adam(b2, mb2, vb2, i, secondDelta[i], rate, correction1, correction2)
            adam(b1, mb1, vb1, i, firstDelta[i], rate, correction1, correction2)
            for (j in 0 until hidden) {
                adam(w2[i], mw2[i], vw2[i], j, secondDelta[i] * pass.first[j], rate, correction1, correction2)
            }
            for (j in 0 until inputSize) {
                val c1 = if (inputSize == STRATEGIC_INPUTS && j >= INPUTS)
                    strategicCorrection1 else correction1
                val c2 = if (inputSize == STRATEGIC_INPUTS && j >= INPUTS)
                    strategicCorrection2 else correction2
                adam(w1[i], mw1[i], vw1[i], j, firstDelta[i] * input[j], rate, c1, c2)
            }
        }
        adamScalar(outputDelta, rate, correction1, correction2)
        val loss = max(pass.logit.toDouble(), 0.0) -
            pass.logit.toDouble() * target + ln1p(exp(-kotlin.math.abs(pass.logit.toDouble())))

        return TrainStats(
            loss = loss,
            probability = probability,
            gradNorm1 = sqrt(norm1Squared.toDouble()),
            gradNorm2 = sqrt(norm2Squared.toDouble()),
            gradNorm3 = sqrt(norm3Squared.toDouble())
        )
    }


    /**
     * Fine-tunes only the 12 appended strategic input columns.
     * Every V5 parameter and optimizer moment is deliberately immutable.
     */
    internal fun trainStrategicFeaturesOnly(
        input: FloatArray,
        target: Double,
        learningRate: Double
    ): TrainStats {
        require(inputSize == STRATEGIC_INPUTS) { "Strategic-only training requires 206 inputs" }
        require(input.size == inputSize && target in 0.0..1.0)
        require(learningRate > 0.0 && learningRate.isFinite())
        val pass = forward(input)
        val probability = sigmoid(pass.logit.toDouble())
        val outputDelta = (probability - target).toFloat()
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

        strategicInputOptimizerStep++
        val c1 = 1.0 - 0.9.pow(strategicInputOptimizerStep)
        val c2 = 1.0 - 0.999.pow(strategicInputOptimizerStep)
        val rate = learningRate.toFloat()
        var strategicGradSquared = 0.0
        for (i in 0 until hidden) {
            for (j in INPUTS until STRATEGIC_INPUTS) {
                val gradient = firstDelta[i] * input[j]
                strategicGradSquared += gradient.toDouble() * gradient.toDouble()
                adam(w1[i], mw1[i], vw1[i], j, gradient, rate, c1, c2)
            }
        }
        val loss = max(pass.logit.toDouble(), 0.0) -
            pass.logit.toDouble() * target + ln1p(exp(-kotlin.math.abs(pass.logit.toDouble())))
        return TrainStats(
            loss = loss,
            probability = probability,
            gradNorm1 = sqrt(strategicGradSquared),
            gradNorm2 = 0.0,
            gradNorm3 = 0.0
        )
    }

    /** Exact guard used by tests to prove the original V5 network and Adam state did not drift. */
    internal fun frozenCoreMatches(reference: NeuralValueNetworkV2): Boolean {
        if (inputSize != STRATEGIC_INPUTS || reference.inputSize != INPUTS) return false
        fun sameRows(left: Array<FloatArray>, right: Array<FloatArray>, columns: Int = -1): Boolean =
            left.indices.all { i ->
                val count = if (columns < 0) left[i].size else columns
                (0 until count).all { j -> left[i][j].toBits() == right[i][j].toBits() }
            }
        fun same(left: FloatArray, right: FloatArray): Boolean =
            left.size == right.size && left.indices.all { left[it].toBits() == right[it].toBits() }
        return optimizerStep == reference.optimizerStep &&
            scheduleTotalSteps == reference.scheduleTotalSteps &&
            sameRows(w1, reference.w1, INPUTS) &&
            same(b1, reference.b1) && sameRows(mw1, reference.mw1, INPUTS) &&
            same(mb1, reference.mb1) && sameRows(vw1, reference.vw1, INPUTS) &&
            same(vb1, reference.vb1) && sameRows(w2, reference.w2) &&
            same(b2, reference.b2) && sameRows(mw2, reference.mw2) &&
            same(mb2, reference.mb2) && sameRows(vw2, reference.vw2) &&
            same(vb2, reference.vb2) && same(w3, reference.w3) &&
            b3.toBits() == reference.b3.toBits() && same(mw3, reference.mw3) &&
            mb3.toBits() == reference.mb3.toBits() && same(vw3, reference.vw3) &&
            vb3.toBits() == reference.vb3.toBits()
    }

    private fun adamScalar(gradient: Float, rate: Float, c1: Double, c2: Double) {
        val g = gradient
        mb3 = 0.9f * mb3 + 0.1f * g
        vb3 = 0.999f * vb3 + 0.001f * g * g
        val m = (mb3 / c1).toFloat()
        val v = (vb3 / c2).toFloat()
        b3 -= rate * m / (sqrt(v) + 1e-8f)
    }

    private fun adam(
        weights: FloatArray,
        firstMoment: FloatArray,
        secondMoment: FloatArray,
        index: Int,
        gradient: Float,
        rate: Float,
        correction1: Double,
        correction2: Double
    ) {
        firstMoment[index] = 0.9f * firstMoment[index] + 0.1f * gradient
        secondMoment[index] = 0.999f * secondMoment[index] + 0.001f * gradient * gradient
        val m = (firstMoment[index] / correction1).toFloat()
        val v = (secondMoment[index] / correction2).toFloat()
        weights[index] -= rate * m / (sqrt(v) + 1e-8f)
    }

    private fun forward(input: FloatArray): Pass {
        require(input.size == inputSize)
        val first = FloatArray(hidden)
        for (i in 0 until hidden) {
            var sum = b1[i]
            for (j in 0 until inputSize) sum += w1[i][j] * input[j]
            first[i] = max(0f, sum)
        }
        val second = FloatArray(hidden)
        for (i in 0 until hidden) {
            var sum = b2[i]
            for (j in 0 until hidden) sum += w2[i][j] * first[j]
            second[i] = max(0f, sum)
        }
        var logit = b3
        for (i in 0 until hidden) logit += w3[i] * second[i]
        return Pass(first, second, logit)
    }

    fun serialize(): String = buildString {
        val format = when {
            inputSize == INPUTS -> MAGIC
            legacyStrategicAdamCorrection -> STRATEGIC_MAGIC_V3
            else -> STRATEGIC_MAGIC_V4
        }
        appendLine(format)
        appendLine("$inputSize,128,128,1")
        appendLine(optimizerStep)
        appendLine(scheduleTotalSteps)
        if (inputSize == STRATEGIC_INPUTS && !legacyStrategicAdamCorrection) {
            appendLine(strategicInputOptimizerStep)
        }
        fun vector(values: FloatArray) { appendLine(values.joinToString(",")) }
        fun matrix(values: Array<FloatArray>) { for (row in values) vector(row) }
        matrix(w1); vector(b1); matrix(w2); vector(b2); vector(w3); vector(floatArrayOf(b3))
        matrix(mw1); vector(mb1); matrix(mw2); vector(mb2); vector(mw3); vector(floatArrayOf(mb3))
        matrix(vw1); vector(vb1); matrix(vw2); vector(vb2); vector(vw3); vector(floatArrayOf(vb3))
    }

    private fun gaussian(random: Random): Float {
        val u1 = random.nextDouble().coerceAtLeast(1e-12)
        val u2 = random.nextDouble()
        return (sqrt(-2.0 * kotlin.math.ln(u1)) * kotlin.math.cos(2.0 * Math.PI * u2)).toFloat()
    }

    private fun sigmoid(value: Double): Double =
        if (value >= 0.0) 1.0 / (1.0 + exp(-value))
        else exp(value) / (1.0 + exp(value))

    private fun Double.pow(exponent: Long): Double = kotlin.math.exp(exponent * kotlin.math.ln(this))
}
