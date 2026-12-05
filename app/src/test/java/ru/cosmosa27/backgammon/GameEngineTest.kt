package ru.cosmosa27.backgammon

import org.junit.Assert.*
import org.junit.Test

class GameEngineTest {

    @Test fun engineRequiresHomeMoveBeforeBearingOffWithFiveAndOne() {
        val position = Position(List(24) { i -> when (i) {
            20, 23 -> 1 // Белые: пункты 4 и 1
            12 -> -15
            else -> 0
        } })
        val engine = GameEngine(position) { 5 to 1 }

        engine.roll()
        assertTrue(engine.whiteTurn)
        assertTrue("Сначала должен быть доступен ход единицей внутри дома",
            engine.legalMoves().any { it.die == 1 && it.to != -1 })
        assertFalse("Пока есть ход внутри дома, выброс пятёркой запрещён",
            engine.legalMoves().any { it == Move(from = 20, to = -1, die = 5) })

        assertTrue("Обязательный ход внутри дома должен быть принят", engine.moveTo(20, 21))
        assertEquals(listOf(5), engine.dice)
        assertTrue("После хода внутри дома пятёрка должна разрешать выброс",
            engine.legalMoves().any { it.to == -1 && it.die == 5 })

        assertTrue(engine.moveTo(21, -1))
        assertFalse("После использования обеих костей ход должен перейти чёрным", engine.whiteTurn)
        assertEquals(1, engine.whiteBarredOff)
    }

    @Test fun playerCanUndoOnlyTheFirstCheckerActionOfTheTurn() {
        val engine = GameEngine { 6 to 5 }
        engine.openingRoll()
        val initial = engine.points.toList()
        val diceBefore = engine.dice.toList()

        assertTrue(engine.moveTo(0, 6))
        assertTrue(engine.canUndoPlayerMove)
        assertTrue(engine.undoPlayerMove())
        assertEquals(initial, engine.points.toList())
        assertEquals(diceBefore, engine.dice.toList())

        assertTrue(engine.moveTo(0, 6))
        assertTrue("Undo should be available again after a new first move", engine.canUndoPlayerMove)
        assertTrue(engine.undoPlayerMove())
        assertEquals(initial, engine.points.toList())
        assertEquals(diceBefore, engine.dice.toList())
        assertTrue(engine.canUndoPlayerMove.not())
    }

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
        assertTrue(move!!.to == -1 || move.to > move.from)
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

    @Test fun secondPlayerGetsTwoHeadMovesOnlyOnFirstDoubleThreeFourOrSix() {
        val rolls = ArrayDeque(listOf(5 to 1, 4 to 4, 1 to 2, 4 to 4))
        val engine = GameEngine { rolls.removeFirst() }

        engine.openingRoll()
        assertTrue(engine.whiteTurn)
        assertTrue(engine.move(0, 5))
        assertTrue(engine.move(5, 6))
        assertFalse(engine.whiteTurn)

        engine.roll()
        assertEquals(4, engine.dice.size)
        assertTrue(engine.move(12, 16))
        assertTrue("The second checker may also leave the head on the special first double",
            engine.legalMoves().any { it.from == 12 && it.to == 16 })

        while (!engine.whiteTurn && engine.dice.isNotEmpty()) {
            val move = engine.legalMoves().firstOrNull() ?: break
            engine.move(move.from, move.to)
        }
        assertTrue(engine.whiteTurn)

        engine.roll()
        while (engine.whiteTurn && engine.dice.isNotEmpty()) {
            val move = engine.legalMoves().firstOrNull() ?: break
            engine.move(move.from, move.to)
        }
        assertFalse(engine.whiteTurn)

        engine.roll()
        val ordinaryHeadMove = engine.legalMoves().first { it.from == 12 }
        assertTrue(engine.move(ordinaryHeadMove.from, ordinaryHeadMove.to))
        assertFalse("A later double must not permit a second checker from the head",
            engine.legalMoves().any { it.from == 12 })
    }

    @Test fun secondPlayersFirstDoubleTwoDoesNotGrantHeadException() {
        val rolls = ArrayDeque(listOf(5 to 1, 2 to 2))
        val engine = GameEngine { rolls.removeFirst() }

        engine.openingRoll()
        assertTrue(engine.move(0, 5))
        assertTrue(engine.move(5, 6))
        engine.roll()
        assertTrue(engine.move(12, 14))
        assertFalse(engine.legalMoves().any { it.from == 12 })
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
    @Test fun equalOpeningRollsAreRepeatedAutomatically() {
        val rolls = ArrayDeque(listOf(4 to 4, 6 to 2))
        val engine = GameEngine { rolls.removeFirst() }
        engine.openingRoll()
        assertTrue(engine.whiteTurn)
        assertEquals(listOf(6, 2), engine.dice)
        assertTrue(rolls.isEmpty())
    }

    @Test fun playerCanChooseOneDieSeparatelyWhenSameCheckerCanUseBothDice() {
        val engine = GameEngine { 6 to 5 }
        engine.openingRoll()

        assertTrue(engine.whiteTurn)
        assertTrue("The one-die destination must remain selectable", 6 in engine.legalDestinations(0))
        assertTrue("A one-die move must not be forced into the combined route", engine.moveTo(0, 6))

        assertEquals(14, engine.points[0])
        assertEquals(1, engine.points[6])
        assertEquals(listOf(5), engine.dice)
        assertTrue(engine.whiteTurn)
    }

    @Test fun playerCanMoveOneCheckerByTheSumOfBothDiceInOneAction() {
        val engine = GameEngine { 6 to 5 }
        engine.openingRoll()
        assertTrue(engine.whiteTurn)
        assertTrue("The combined destination should be selectable",
            11 in engine.legalDestinations(0))
        val route = engine.legalMovePath(0, 11)
        assertEquals(2, route.size)
        assertEquals(11, route.sumOf { it.die })
        assertTrue(engine.moveTo(0, 11))
        assertEquals(14, engine.points[0])
        assertEquals(1, engine.points[11])
        assertTrue(engine.dice.isEmpty())
        assertFalse(engine.whiteTurn)
    }

}
