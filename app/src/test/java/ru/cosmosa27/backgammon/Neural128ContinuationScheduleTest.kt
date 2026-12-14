package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class Neural128ContinuationScheduleTest {
    @Test
    fun resumedScheduleUsesLocalWarmupAndNeverCollapsesToZero() {
        val base = 0.0005
        val total = 3200L
        val first = Neural128Training.continuationLearningRate(base, 0L, total)
        val peak = Neural128Training.continuationLearningRate(base, 160L, total)
        val last = Neural128Training.continuationLearningRate(base, total - 1L, total)

        assertTrue("Warmup must start above the minimum learning rate", first > base * 0.10)
        assertEquals("Warmup must reach the configured base rate", base, peak, 1e-12)
        assertEquals("Cosine decay must stop at 10% of base, not zero", base * 0.10, last, 1e-12)
    }

    @Test
    fun strategicUpgradePreservesFrozenCheckpointPredictionsAndRoundTrips() {
        val original = NeuralValueNetworkV2.create(seed = 271828)
        val upgraded = original.withStrategicFeatures()
        val position = Position.initial()

        assertEquals(194, original.inputFeatureCount)
        assertEquals(206, upgraded.inputFeatureCount)
        assertEquals(
            original.probability(position, Side.WHITE),
            upgraded.probability(position, Side.WHITE),
            1e-12
        )
        assertEquals(
            original.probability(position, Side.BLACK),
            upgraded.probability(position, Side.BLACK),
            1e-12
        )

        val restored = NeuralValueNetworkV2.deserialize(upgraded.serialize())
        assertEquals(206, restored.inputFeatureCount)
        assertEquals(upgraded.serialize(), restored.serialize())
    }
}
