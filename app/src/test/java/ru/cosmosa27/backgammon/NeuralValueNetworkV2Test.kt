package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NeuralValueNetworkV2Test {
    @Test
    fun creates128By128ModelAndReturnsProbability() {
        val model = NeuralValueNetworkV2.create(seed = 17)
        val probability = model.probability(Position.initial(), Side.WHITE)
        assertTrue(probability > 0.0 && probability < 1.0)
    }

    @Test
    fun adamTrainingReducesSingleSampleLoss() {
        val model = NeuralValueNetworkV2.create(seed = 19)
        val features = NeuralPositionEvaluator.encode(Position.initial(), Side.WHITE)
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
        val features = NeuralPositionEvaluator.encode(Position.initial(), Side.BLACK)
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
