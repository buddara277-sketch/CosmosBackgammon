package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NeuralPositionEvaluatorTest {

    @Test
    fun featureVectorHasExpandedNardeShapeAndBoundedValues() {
        val encoded = NeuralPositionEvaluator.encode(Position.initial(), Side.WHITE)
        assertEquals(203, encoded.size)
        assertTrue(encoded.take(194).all { it in 0f..1f })
        assertTrue(encoded.drop(194).all { it in -1f..1f })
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
    fun globalFeaturesExposePipAndContactSignals() {
        val encoded = NeuralPositionEvaluator.encode(Position.initial(), Side.WHITE)
        assertTrue(encoded[195] in 0f..1f)
        assertTrue(encoded[196] in 0f..1f)
        assertEquals(0f, encoded[201], 0f)
        assertEquals(1f, encoded[202], 0f)
        assertEquals(0f, encoded[192], 0f)
        assertEquals(0f, encoded[193], 0f)
    }

    @Test
    fun sideToMoveIsEncodedRelativeToEvaluationPerspective() {
        val position = Position.initial()
        val ownTurn = NeuralPositionEvaluator.encode(position, Side.WHITE, Side.WHITE)
        val opponentTurn = NeuralPositionEvaluator.encode(position, Side.WHITE, Side.BLACK)
        assertEquals(1f, ownTurn[202], 0f)
        assertEquals(0f, opponentTurn[202], 0f)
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
    fun legacyV1CheckpointMigratesToExpandedNetwork() {
        val zeros194 = List(194) { "0.0" }.joinToString(",")
        val snapshot = listOf(
            "COSMOS_NARDE_MLP_V1", "1", zeros194, "0.0",
            "0.0", "0.0", "0.0", "0.0"
        ).joinToString("\n")
        val migrated = NeuralPositionEvaluator.deserialize(snapshot)
        assertEquals(128, migrated.hiddenSizeForTest())
        assertTrue(migrated.value(Position.initial(), Side.WHITE) in -1.0..1.0)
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
