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
    fun strategicUpgradeUsesFreshAdamClockForNewInputsAndPersistsIt() {
        val original = NeuralValueNetworkV2.create(seed = 314159)
        val position = Position.initial()
        val baseFeatures = original.encode(position, Side.WHITE)
        repeat(1000) { index ->
            original.trainFeatures(baseFeatures, if (index % 2 == 0) 1.0 else 0.0, 0.0005)
        }

        val oldGlobalStep = original.optimizerUpdates
        val upgraded = original.withStrategicFeatures()
        assertEquals(oldGlobalStep, upgraded.optimizerUpdates)
        assertEquals(0L, upgraded.strategicInputUpdates)

        upgraded.trainFeatures(upgraded.encode(position, Side.WHITE), 0.5, 0.0005)
        assertEquals(oldGlobalStep + 1L, upgraded.optimizerUpdates)
        assertEquals(1L, upgraded.strategicInputUpdates)
        val snapshot = upgraded.serialize()
        assertTrue(snapshot.startsWith("COSMOS_NARDE_MLP_V4_STRATEGIC\n206,128,128,1"))

        val restored = NeuralValueNetworkV2.deserialize(snapshot)
        assertEquals(1L, restored.strategicInputUpdates)
        assertEquals(snapshot, restored.serialize())
        restored.trainFeatures(restored.encode(position, Side.WHITE), 0.75, 0.0005)
        assertEquals(2L, restored.strategicInputUpdates)

        val legacyLines = snapshot.trimEnd().lines().toMutableList()
        legacyLines[0] = "COSMOS_NARDE_MLP_V3_STRATEGIC"
        legacyLines.removeAt(4) // V3 has no independent strategic-input Adam clock.
        val legacySnapshot = legacyLines.joinToString("\\n", postfix = "\\n")
        val legacyRestored = NeuralValueNetworkV2.deserialize(legacySnapshot)
        assertEquals(legacySnapshot, legacyRestored.serialize())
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
