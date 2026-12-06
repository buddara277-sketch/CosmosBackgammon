package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NeuralPositionEvaluatorTest {

    @Test
    fun featureVectorHasNardeAi194ShapeAndBoundedValues() {
        val encoded = NeuralPositionEvaluator.encode(Position.initial(), Side.WHITE)
        assertEquals(194, encoded.size)
        assertTrue(encoded.all { it in 0f..1f })
        assertEquals(1f, encoded[23 * 8], 0f)
        assertEquals(1f, encoded[11 * 8 + 4], 0f)
    }

    @Test
    fun mirroredInitialPositionHasSameCanonicalEncodingForBothSides() {
        val initial = Position.initial()
        val white = NeuralPositionEvaluator.encode(initial, Side.WHITE)
        val black = NeuralPositionEvaluator.encode(initial, Side.BLACK)
        assertTrue(white.contentEquals(black))
    }

    @Test
    fun evaluatorIsDeterministicAndReturnsBoundedValue() {
        val evaluator = NeuralPositionEvaluator(seed = 42)
        val position = Position.initial()
        val first = evaluator.value(position, Side.WHITE)
        val second = evaluator.value(position, Side.WHITE)
        assertEquals(first, second, 0.0)
        assertTrue(first in -1.0..1.0)
    }


    @Test
    fun nardeAiEncoderUsesScaledOverflowInsteadOfLegacyBinaryFlag() {
        val position = Position.initial()
        val legacy = NeuralPositionEvaluator.encode(position, Side.WHITE)
        val compatible = NeuralPositionEvaluator.encodeNardeAiCompatible(position, Side.WHITE)
        val overflowIndex = 23 * 8 + 3
        assertEquals(1f, legacy[overflowIndex], 0f)
        assertEquals(6f, compatible[overflowIndex], 0f)
    }

    @Test
    fun nardeAiSnapshotRoundTripsWithItsFeatureEncoding() {
        val original = NeuralPositionEvaluator(
            hidden = 16, seed = 321, nardeAiCompatibleEncoding = true
        )
        val position = Position.initial()
        val expected = original.value(position, Side.WHITE)
        val snapshot = original.serialize()
        assertTrue(snapshot.startsWith("COSMOS_NARDE_MLP_NARDEAI_V1\\n"))

        val restored = NeuralPositionEvaluator.deserialize(snapshot)
        assertEquals(expected, restored.value(position, Side.WHITE), 0.0)
        assertEquals(
            restored.valueFeatures(
                NeuralPositionEvaluator.encodeNardeAiCompatible(position, Side.WHITE)
            ),
            restored.value(position, Side.WHITE),
            0.0
        )
    }

    @Test
    fun trainingStepReducesErrorOnTheSameSample() {
        val evaluator = NeuralPositionEvaluator(seed = 19)
        val features = NeuralPositionEvaluator.encode(Position.initial(), Side.WHITE)
        val target = 0.8
        val before = (evaluator.valueFeatures(features) - target).let { it * it }
        repeat(30) { evaluator.trainFeatures(features, target, learningRate = 0.03) }
        val after = (evaluator.valueFeatures(features) - target).let { it * it }
        assertTrue("Training should reduce sample error: before=$before after=$after", after < before)
    }

    @Test
    fun serializedWeightsRoundTripWithoutChangingOutput() {
        val original = NeuralPositionEvaluator(hidden = 16, seed = 123)
        val position = Position.initial()
        val before = original.value(position, Side.BLACK)
        val restored = NeuralPositionEvaluator.deserialize(original.serialize())
        assertEquals(before, restored.value(position, Side.BLACK), 0.0)
    }

    @Test
    fun experimentalSearchOnlyReturnsLegalFirstMove() {
        val position = Position.initial()
        val dice = listOf(2, 5)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)
        val chosen = ExperimentalNeuralSearch.chooseMove(
            position = position,
            side = Side.BLACK,
            dice = dice,
            headMoves = 0,
            allowTwoFromHead = false,
            legalFirstMoves = legal,
            evaluator = NeuralPositionEvaluator(seed = 7)
        )
        assertTrue(chosen in legal)
    }
}
