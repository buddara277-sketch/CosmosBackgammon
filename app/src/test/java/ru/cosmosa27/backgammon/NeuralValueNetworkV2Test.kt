package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.random.Random

class NeuralValueNetworkV2Test {
    @Test
    fun creates128By128ModelAndReturnsProbability() {
        val model = NeuralValueNetworkV2.create(seed = 17)
        val probability = model.probability(Position.initial(), Side.WHITE)
        assertTrue(probability > 0.0 && probability < 1.0)
    }

    @Test
    fun importsOrion128WithExactTanhToSigmoidEquivalence() {
        val candidates = listOf(
            File("src/main/assets/orion128.txt"),
            File("app/src/main/assets/orion128.txt")
        )
        val asset = candidates.firstOrNull { it.isFile }
        assertTrue("Orion128 asset must be present in unit-test checkout", asset != null)
        val snapshot = asset!!.readText()
        val orion = NeuralPositionEvaluator.deserialize(snapshot)
        val v2 = NeuralValueNetworkV2.fromOrionSnapshot(snapshot)
        val random = Random(128194)
        repeat(300) {
            val points = MutableList(24) { 0 }
            val order = (0 until 24).shuffled(random)
            for (index in 0 until 12) {
                points[order[index]] = if (index < 3) 2 else 1
                points[order[index + 12]] = -(if (index < 3) 2 else 1)
            }
            val position = Position(points, whiteOff = 0, blackOff = 0)
            for (side in Side.values()) {
                val expected = (orion.value(position, side) + 1.0) / 2.0
                val actual = v2.probability(position, side)
                assertTrue(
                    "Orion/V2 transfer mismatch: expected=$expected actual=$actual",
                    kotlin.math.abs(actual - expected) < 1e-5
                )
            }
        }
    }

    @Test
    fun failedOrionImportFallsBackToSeededRandomWeights() {
        val initialization = NeuralValueNetworkV2.fromOrionSnapshotOrRandom("invalid checkpoint", 77)
        assertFalse(initialization.importedOrion)
        assertTrue(initialization.model.serialize().startsWith("COSMOS_NARDE_MLP_V2"))
        assertTrue(initialization.diagnostic.contains("random initialization"))
    }

    @Test
    fun adamTrainingReducesSingleSampleLoss() {
        val model = NeuralValueNetworkV2.create(seed = 19)
        val features = model.encode(Position.initial(), Side.WHITE)
        val before = model.probabilityFeatures(features)
        var lastLoss = Double.POSITIVE_INFINITY
        repeat(30) {
            lastLoss = model.trainFeatures(features, 1.0, 0.0005).loss
        }
        val after = model.probabilityFeatures(features)
        assertTrue("Positive target should increase predicted win probability", after > before)
        assertTrue("Loss should remain finite", lastLoss.isFinite())
    }

    @Test
    fun checkpointRoundTripPreservesPredictionAndAdamState() {
        val model = NeuralValueNetworkV2.create(seed = 23)
        val features = model.encode(Position.initial(), Side.BLACK)
        model.trainFeatures(features, 0.0, 0.0005)
        val expected = model.probabilityFeatures(features)
        val restored = NeuralValueNetworkV2.deserialize(model.serialize())
        assertEquals(expected, restored.probabilityFeatures(features), 1e-7)
        val next = restored.trainFeatures(features, 1.0, 0.0005)
        assertTrue(next.loss.isFinite())
    }

    @Test
    fun cosineScheduleStartsAtBaseAndEndsAtZero() {
        assertEquals(0.001, NeuralValueNetworkV2.cosineLearningRate(0.001, 0, 100), 1e-12)
        assertEquals(0.0, NeuralValueNetworkV2.cosineLearningRate(0.001, 100, 100), 1e-12)
    }
}
