package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RulesBackedValidationSetTest {
    @Test
    fun generatedPositionsPreserveBothFifteenCheckerInventories() {
        val positions = RulesBackedValidationSet.reachablePositions(seed = 2712, maxTurns = 40)

        assertFalse("A legal replay should produce positions", positions.isEmpty())
        positions.forEach { position ->
            assertEquals(15, position.checkers(Side.WHITE))
            assertEquals(15, position.checkers(Side.BLACK))
        }
    }

    @Test
    fun strategicEvaluationIsPerspectiveSymmetric() {
        val positions = RulesBackedValidationSet.reachablePositions(seed = 7319, maxTurns = 24)

        positions.forEach { position ->
            val white = StrategicEvaluator.raw(position, Side.WHITE)
            val black = StrategicEvaluator.raw(position, Side.BLACK)
            assertEquals(-white, black, 0.000001)
            assertTrue(StrategicEvaluator.value(position, Side.WHITE) in -1.0..1.0)
        }
    }
}
