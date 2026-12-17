package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Contract tests for expanding the frozen V5 evaluator with strategic inputs.
 * The 12 new input weights must be zero-initialized so the expanded network
 * starts as an exact functional copy of V5 before strategic fine-tuning.
 */
class StrategicFeatureExpansionTest {

    @Test
    fun strategicExpansionPreservesFrozenV5Predictions() {
        val v5 = NeuralValueNetworkV2.create(seed = 20261217)
        val expanded = v5.withStrategicFeatures()

        val positions = listOf(
            Position.initial(),
            positionWithPrimeStructure(),
            positionWithDistributedCheckers()
        )

        for (position in positions) {
            for (side in Side.values()) {
                assertEquals(
                    "Strategic expansion must not perturb V5 before training: side=$side",
                    v5.value(position, side),
                    expanded.value(position, side),
                    1e-12
                )
            }
        }
    }

    @Test
    fun strategicEncoderAddsTwelveFiniteFeaturesAndRoundTrips() {
        val model = NeuralValueNetworkV2.create(seed = 20261217).withStrategicFeatures()
        val positions = listOf(
            Position.initial(),
            positionWithPrimeStructure(),
            positionWithDistributedCheckers()
        )

        for (position in positions) {
            for (side in Side.values()) {
                val encoded = model.encode(position, side)
                assertEquals(NeuralValueNetworkV2.STRATEGIC_INPUTS, encoded.size)
                assertTrue("All strategic inputs must be finite", encoded.all { it.isFinite() })
                assertTrue("Strategic features must be finite", StrategicPositionFeatures.encode(position, side).all { it.isFinite() })
            }
        }

        val restored = NeuralValueNetworkV2.deserialize(model.serialize())
        for (position in positions) {
            for (side in Side.values()) {
                assertEquals(model.value(position, side), restored.value(position, side), 0.0)
            }
        }
    }

    @Test
    fun strategicFeaturesAreColorSwapAndRotationInvariant() {
        val original = positionWithDistributedCheckers()
        val mirroredPoints = MutableList(24) { 0 }
        for (point in 0 until 24) {
            val canonical = (23 - Side.WHITE.progress(point) + 24) % 24
            val mirroredPoint = (0 until 24).first {
                (23 - Side.BLACK.progress(it) + 24) % 24 == canonical
            }
            mirroredPoints[mirroredPoint] = -original.points[point]
        }
        val mirrored = Position(
            mirroredPoints,
            whiteOff = original.blackOff,
            blackOff = original.whiteOff
        )

        val white = StrategicPositionFeatures.encode(original, Side.WHITE)
        val black = StrategicPositionFeatures.encode(mirrored, Side.BLACK)
        assertTrue("Strategic features must use the same canonical orientation", white.contentEquals(black))
    }

    private fun positionWithPrimeStructure(): Position {
        val points = MutableList(24) { 0 }
        points[Side.WHITE.pointAt(4)] = 2
        points[Side.WHITE.pointAt(5)] = 2
        points[Side.WHITE.pointAt(6)] = 2
        points[Side.WHITE.pointAt(7)] = 2
        points[Side.WHITE.pointAt(8)] = 2
        points[Side.WHITE.pointAt(9)] = 2
        points[Side.WHITE.pointAt(10)] = 3
        points[Side.BLACK.pointAt(3)] = -2
        points[Side.BLACK.pointAt(12)] = -2
        points[Side.BLACK.pointAt(18)] = -2
        points[Side.BLACK.pointAt(20)] = -2
        points[Side.BLACK.pointAt(22)] = -2
        return Position(points)
    }

    private fun positionWithDistributedCheckers(): Position {
        val points = MutableList(24) { 0 }
        val whiteProgress = listOf(0, 2, 4, 7, 9, 12, 14, 16, 18, 20, 22)
        val blackProgress = listOf(1, 3, 5, 8, 10, 13, 15, 17, 19, 21, 23)
        whiteProgress.forEachIndexed { index, progress ->
            points[Side.WHITE.pointAt(progress)] = if (index < 4) 2 else 1
        }
        blackProgress.forEachIndexed { index, progress ->
            points[Side.BLACK.pointAt(progress)] = -(if (index < 4) 2 else 1)
        }
        return Position(points, whiteOff = 0, blackOff = 0)
    }
}
