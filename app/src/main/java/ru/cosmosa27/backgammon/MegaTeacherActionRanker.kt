package ru.cosmosa27.backgammon

import kotlin.math.max

/**
 * Portable inference adapter for a trained Mega Teacher state-action MLP.
 *
 * The scorer only ranks complete candidate paths supplied by Rules.kt. It
 * never generates moves, applies moves, or changes any production evaluator.
 */
internal class MegaTeacherActionRanker private constructor(
    val planId: String,
    val trainingDataSha256: String,
    val checkpointSha256: String,
    private val weights: List<Array<FloatArray>>,
    private val biases: List<FloatArray>
) {
    fun score(features: FloatArray): Double {
        require(features.size == FEATURE_COUNT) {
            "Expected $FEATURE_COUNT state-action features, got ${features.size}"
        }
        var values = features.copyOf()
        for (layer in weights.indices) {
            val next = FloatArray(weights[layer].size)
            for (row in weights[layer].indices) {
                var sum = biases[layer][row]
                for (column in values.indices) sum += weights[layer][row][column] * values[column]
                next[row] = if (layer == weights.lastIndex) sum else max(0f, sum)
            }
            values = next
        }
        return values.single().toDouble()
    }

    fun scoreCandidate(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        moves: List<Move>
    ): Double = score(
        MegaTeacherFeatureEncoder.encodeCandidate(
            position, side, dice, headMoves, allowTwoFromHead, moves
        )
    )

    companion object {
        const val FEATURE_COUNT = 294
        private const val MAGIC = "COSMOS_MEGA_TEACHER_MLP_V1"
        private const val FEATURE_SCHEMA = "cosmos-mega-teacher-state-action/v2"

        fun deserialize(snapshot: String): MegaTeacherActionRanker {
            val lines = snapshot.trimEnd().lines()
            require(lines.size >= 7 && lines[0] == MAGIC) { "Unsupported Mega Teacher model format" }
            require(lines[1] == "FEATURE_SCHEMA=$FEATURE_SCHEMA") { "Unsupported feature schema" }
            require(lines[2] == "FEATURE_COUNT=$FEATURE_COUNT") { "Unsupported feature count" }

            fun metadata(prefix: String): String {
                val line = lines.firstOrNull { it.startsWith(prefix) }
                    ?: error("Missing model metadata: $prefix")
                return line.substring(prefix.length).also { require(it.isNotBlank()) }
            }
            fun digest(prefix: String): String = metadata(prefix).also {
                require(it.length == 64 && it.all { char -> char in "0123456789abcdef" }) {
                    "Invalid SHA-256 metadata: $prefix"
                }
            }

            val planId = digest("PLAN_ID=")
            val dataHash = digest("TRAINING_DATA_SHA256=")
            val checkpointHash = digest("CHECKPOINT_SHA256=")
            val layerCount = metadata("LAYER_COUNT=").toIntOrNull()
                ?: error("Invalid layer count")
            require(layerCount in 1..8) { "Unsupported layer count" }

            var cursor = 7
            var expectedInput = FEATURE_COUNT
            val weights = mutableListOf<Array<FloatArray>>()
            val biases = mutableListOf<FloatArray>()
            repeat(layerCount) { layerIndex ->
                val dimensions = lines.getOrNull(cursor++)?.removePrefix("LAYER=")
                    ?: error("Missing layer $layerIndex header")
                val parts = dimensions.split(",")
                require(parts.size == 2) { "Invalid layer dimensions" }
                val inputWidth = parts[0].toIntOrNull() ?: error("Invalid layer input width")
                val outputWidth = parts[1].toIntOrNull() ?: error("Invalid layer output width")
                require(inputWidth == expectedInput && outputWidth in 1..512) {
                    "Invalid dimensions in layer $layerIndex"
                }
                val layerWeights = Array(outputWidth) {
                    val line = lines.getOrNull(cursor++) ?: error("Missing layer weight row")
                    require(line.startsWith("W=")) { "Invalid layer weight row" }
                    val values = parseVector(line.removePrefix("W="))
                    require(values.size == inputWidth) { "Wrong layer weight width" }
                    values
                }
                val biasLine = lines.getOrNull(cursor++) ?: error("Missing layer bias")
                require(biasLine.startsWith("B=")) { "Invalid layer bias" }
                val layerBiases = parseVector(biasLine.removePrefix("B=")).also {
                    require(it.size == outputWidth) { "Wrong layer bias width" }
                }
                weights += layerWeights
                biases += layerBiases
                expectedInput = outputWidth
            }
            require(expectedInput == 1) { "Mega Teacher model must have one scalar output" }
            require(cursor == lines.size) { "Unexpected trailing model data" }
            return MegaTeacherActionRanker(planId, dataHash, checkpointHash, weights, biases)
        }

        private fun parseVector(text: String): FloatArray {
            require(text.isNotBlank()) { "Empty model vector" }
            return text.split(",").map { token ->
                token.toFloatOrNull()?.also {
                    require(it.isFinite()) { "Model contains a non-finite value" }
                } ?: error("Invalid model number")
            }.toFloatArray()
        }
    }
}

/** Exact Kotlin counterpart of feature_encoding.py v2; candidate legality is not checked here. */
internal object MegaTeacherFeatureEncoder {
    fun encodeCandidate(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        moves: List<Move>
    ): FloatArray {
        require(dice.size == 2 || dice.size == 4) { "Dice must contain two values or four doubles" }
        require(dice.all { it in 1..6 }) { "Dice values must be in [1, 6]" }
        require(dice.size != 4 || dice.distinct().size == 1) { "Four dice must represent a double" }
        require(headMoves in 0..2) { "headMoves must be in [0, 2]" }
        require(moves.isNotEmpty() && moves.size <= 4 && moves.size <= dice.size) {
            "Candidate must contain one to four moves"
        }

        val features = FloatArray(MegaTeacherActionRanker.FEATURE_COUNT)
        val head = side.head
        for (absolute in 0 until 24) {
            val relative = (absolute - head + 24) % 24
            val signed = position.points[absolute] * side.sign
            features[relative] = max(signed, 0) / 15f
            features[24 + relative] = max(-signed, 0) / 15f
        }
        features[48] = position.off(side) / 15f
        features[49] = position.off(side.opponent()) / 15f
        for (die in 1..6) features[49 + die] = dice.count { it == die } / 4f
        features[56] = headMoves / 2f
        features[57] = if (allowTwoFromHead) 1f else 0f

        val post = position.points.toMutableList()
        for (move in moves) {
            require(move.from in 0..23 && (move.to == -1 || move.to in 0..23)) {
                "Candidate contains an invalid point"
            }
            require(move.die in 1..6) { "Candidate contains an invalid die" }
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
                        (1..6).any { die ->
                            enteringSide.pointAt(sourceProgress + die) == target
                        }
                }
                if (canEnter) accessible++
            }
            return accessible
        }
        features[58] = ownRelative.count { it > 0 } / 24f
        features[59] = opponentRelative.count { it > 0 } / 24f
        features[60] = ownRelative.sumOf { max(0, it - 2) } / 15f
        features[61] = opponentRelative.sumOf { max(0, it - 2) } / 15f
        features[62] = maxPrime(ownRelative) / 6f
        features[63] = maxPrime(opponentRelative) / 6f
        features[64] = primePotential(ownRelative) / 6f
        features[65] = primePotential(opponentRelative) / 6f
        features[66] = accessibleHomeEntries(side, side.opponent()) / 6f
        features[67] = accessibleHomeEntries(side.opponent(), side) / 6f
        features[68] = blockedBehind(ownRelative, opponentRelative) / 15f
        features[69] = blockedBehind(opponentRelative, ownRelative) / 15f

        val available = dice.toMutableList()
        var cursor = 70
        for (move in moves) {
            require(move.from in 0..23 && (move.to == -1 || move.to in 0..23)) {
                "Candidate contains an invalid point"
            }
            require(move.die in 1..6 && available.remove(move.die)) {
                "Candidate uses a die not present in the roll"
            }
            features[cursor + (move.from - head + 24) % 24] = 1f
            val destination = if (move.to == -1) 24 else (move.to - head + 24) % 24
            features[cursor + 24 + destination] = 1f
            features[cursor + 48 + move.die] = 1f
            features[cursor + 55] = 1f
            cursor += 56
        }
        return features
    }
}
