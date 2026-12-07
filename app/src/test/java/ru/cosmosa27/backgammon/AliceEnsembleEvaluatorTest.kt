package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class AliceEnsembleEvaluatorTest {
    @Test
    fun trainableCopyPreservesAlice64PredictionsWithoutChangingOriginal() {
        val relativePath = "models/alice/cosmos-narde-mlp-v2-logit.txt"
        val modelFile = listOf(File("../" + relativePath), File(relativePath))
            .firstOrNull { it.isFile }
        assertNotNull("Alice 64x64 ensemble file must be present in the repository", modelFile)

        val original = AliceEnsembleEvaluator.deserialize(modelFile!!.readText())
        val trainableCopy = NeuralPositionEvaluator.deserialize(original.toTrainableSnapshot())
        val positions = listOf(
            Position.initial(),
            Position(
                points = List(24) { index ->
                    when (index) {
                        0 -> 8
                        3 -> 3
                        12 -> -7
                        18 -> -8
                        else -> 0
                    }
                },
                whiteOff = 4,
                blackOff = 7
            )
        )
        for (position in positions) {
            for (side in Side.values()) {
                assertEquals(
                    "Converted Alice-Train must start with identical predictions",
                    original.value(position, side),
                    trainableCopy.value(position, side),
                    0.00001
                )
            }
        }
    }

    @Test
    fun loadsAlice64EnsembleAndEvaluatesInitialPosition() {
        val relativePath = "models/alice/cosmos-narde-mlp-v2-logit.txt"
        val modelFile = listOf(File("../" + relativePath), File(relativePath))
            .firstOrNull { it.isFile }
        assertNotNull("Alice 64x64 ensemble file must be present in the repository", modelFile)

        val evaluator = AliceEnsembleEvaluator.deserialize(modelFile!!.readText())
        val whiteValue = evaluator.value(Position.initial(), Side.WHITE)
        val blackValue = evaluator.value(Position.initial(), Side.BLACK)

        assertTrue("Alice must return a finite white-perspective value", whiteValue.isFinite())
        assertTrue("Alice must return a finite black-perspective value", blackValue.isFinite())
        assertTrue("Alice values must stay within the evaluator range", whiteValue in -1.0..1.0)
        assertTrue("Alice values must stay within the evaluator range", blackValue in -1.0..1.0)
    }
}
