package ru.cosmosa27.backgammon

import org.junit.Assert.*
import org.junit.Test
import kotlin.random.Random

class GameEngineTest {

    @Test fun diceGeneratorProducesExpectedDoubleFrequencyAcrossFiftyThousandRolls() {
        // Один RNG на всю серию: обнаруживает случайное пересоздание генератора на каждом ходе.
        val random = Random(0xC05A27)
        val rolls = 50_000
        var doubles = 0
        repeat(rolls) {
            val (a, b) = DiceRoller.roll(random)
            assertTrue(a in 1..6)
            assertTrue(b in 1..6)
            if (a == b) doubles++
        }
        val rate = doubles.toDouble() / rolls
        // Теоретическое p=1/6; границы около ±3σ для n=50 000.
        assertTrue("Unexpected double rate: $doubles/$rolls = $rate",
            rate in 0.161..0.172)
    }

    @Test fun engineAllowsBearingOffExactFiveAndThreeDespiteOtherHomeMoves() {
        val position = Position(List(24) { i -> when (i) {
            18 -> 2
            19 -> 2 // пункт 5
            20 -> 2
            21 -> 3 // пункт 3
            22 -> 3
            23 -> 3
            12 -> -15
            else -> 0
        } })
        val engine = GameEngine(position) { 5 to 3 }

        engine.roll()
        assertTrue(engine.whiteTurn)
        assertTrue("Пятёркой можно снять шашку с точного пункта 5",
            engine.legalMoves().any { it == Move(from = 19, to = -1, die = 5) })
        assertTrue("Тройкой можно снять шашку с точного пункта 3",
            engine.legalMoves().any { it == Move(from = 21, to = -1, die = 3) })

        assertTrue("Шашку с пункта 5 можно снять сразу", engine.moveTo(19, -1))
        assertEquals(listOf(3), engine.dice)
        assertTrue("Затем можно снять шашку с пункта 3", engine.legalMoves().any {
            it == Move(from = 21, to = -1, die = 3)
        })
        assertTrue(engine.moveTo(21, -1))
        assertEquals(2, engine.whiteBarredOff)
    }

    @Test fun engineOffersExactSixBearOffAndTwoPointMoveAsSeparateChoices() {
        // Все 15 белых шашек находятся дома; все пункты 1–6 заняты.
        // При броске 6 и 2 шашку с пункта 6 можно сразу снять шестёркой,
        // либо передвинуть на пункт 4 двойкой — без предварительного хода.
        val position = Position(List(24) { i -> when (i) {
            18 -> 2 // пункт 6
            19 -> 2 // пункт 5
            20 -> 2 // пункт 4
            21 -> 3 // пункт 3
            22 -> 3 // пункт 2
            23 -> 3 // пункт 1
            0 -> -15 // Соперник уже прошёл домашний блок белых.
            else -> 0
        } })
        val engine = GameEngine(position) { 6 to 2 }

        engine.roll()
        assertTrue(engine.whiteTurn)
        assertTrue("С пункта 6 должен быть доступен немедленный выброс шестёркой",
            engine.legalMovePath(18, -1) == listOf(Move(18, -1, 6)))
        assertTrue("С пункта 6 должен оставаться отдельный ход двойкой",
            engine.legalMovePath(18, 20) == listOf(Move(18, 20, 2)))

        assertTrue("Выброс должен выполняться без предварительного перемещения",
            engine.moveTo(18, -1))
        assertEquals(1, engine.whiteBarredOff)
        assertEquals(listOf(2), engine.dice)
        assertTrue(engine.whiteTurn)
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


    @Test fun consumedDiceSlotsKeepOriginalOrderForDifferentDice() {
        assertEquals(listOf(true, false), consumedDiceSlots(listOf(3, 4), listOf(3)))
        assertEquals(listOf(false, true), consumedDiceSlots(listOf(3, 4), listOf(4)))
    }

    @Test fun consumedDiceSlotsFadeDoubleDiceOneAtATime() {
        assertEquals(
            listOf(true, true, true, false),
            consumedDiceSlots(listOf(5, 5, 5, 5), listOf(5, 5, 5))
        )
    }

    @Test fun firstPlayerActionCanBeUndoneIncludingBothDiceInACombinedRoute() {
        val engine = GameEngine { 6 to 5 }
        engine.openingRoll()
        assertTrue(engine.whiteTurn)

        val initialPoints = engine.points.toList()
        assertTrue("The combined 6+5 route should be legal", engine.moveTo(0, 11))
        assertTrue(engine.canUndoFirstMove)
        assertEquals(2, Bot.opponentStyleSamples())

        assertTrue(engine.undoFirstPlayerMove())
        assertEquals(initialPoints, engine.points.toList())
        assertEquals(listOf(6, 5), engine.dice)
        assertTrue(engine.usedDice.isEmpty())
        assertTrue(engine.whiteTurn)
        assertFalse(engine.canUndoFirstMove)
        assertEquals("Undo must also reverse the bot's opponent-style observations",
            0, Bot.opponentStyleSamples())
    }
}
