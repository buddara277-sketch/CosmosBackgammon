package ru.cosmosa27.backgammon

import org.junit.Assert.*
import org.junit.Test

class GameEngineTest {
    @Test fun botTurnCanBeAdvancedOneVisibleMoveAtATime() {
        val engine = GameEngine()
        var attempts = 0
        do {
            engine.reset()
            engine.openingRoll()
            attempts++
        } while (engine.whiteTurn && attempts < 50)

        assertFalse("Opening roll should eventually select the bot", engine.whiteTurn)
        assertTrue(engine.prepareBotTurn())

        val before = engine.points.toList()
        val move = engine.botStep()

        assertNotNull(move)
        assertNotEquals(before, engine.points.toList())
        if (!engine.whiteTurn) {
            assertEquals("Only one checker move should be consumed", 1L, engine.dice.size.toLong())
        } else {
            assertTrue("The bot may finish its turn after its first move", engine.dice.isEmpty())
        }
    }

    @Test fun botCompletesItsTurnWithoutChangingCheckerTotals() {
        val engine = GameEngine()
        var attempts = 0
        do {
            engine.reset()
            engine.openingRoll()
            attempts++
        } while (engine.whiteTurn && attempts < 50)

        assertFalse(engine.whiteTurn)
        engine.botTurn()
        assertTrue("After its opening turn, the bot should pass control to white", engine.whiteTurn)

        val points = engine.points
        assertEquals(15, points.sumOf { maxOf(0, it) } + engine.whiteBarredOff)
        assertEquals(15, points.sumOf { maxOf(0, -it) } + engine.blackBarredOff)
    }
    @Test fun checkerCountsStayConstantDuringManyAlternatingActions() {
        val engine = GameEngine()
        engine.openingRoll()

        repeat(1200) {
            if (!engine.gameOver) {
                if (engine.whiteTurn) {
                    if (engine.dice.isEmpty()) engine.roll()
                    if (engine.whiteTurn && engine.dice.isNotEmpty()) {
                        val moves = engine.legalMoves()
                        if (moves.isNotEmpty()) {
                            val move = moves.random()
                            assertTrue(engine.move(move.from, move.to))
                        }
                    }
                } else if (engine.prepareBotTurn()) {
                    engine.botStep()
                }
            }

            val points = engine.points
            assertEquals(15, points.sumOf { maxOf(0, it) } + engine.whiteBarredOff)
            assertEquals(15, points.sumOf { maxOf(0, -it) } + engine.blackBarredOff)
        }
    }

}
