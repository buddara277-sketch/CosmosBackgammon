package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class BotTest {

    @Test
    fun everyDifficultySelectsOnlyLegalMovesForAnOrdinaryRoll() {
        val position = Position.initial()
        val dice = listOf(2, 5)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)
        assertTrue(legal.isNotEmpty())

        for (difficulty in 1..5) {
            val chosen = Bot.chooseMove(position, Side.BLACK, legal, dice, 0, difficulty)
            assertTrue("Уровень $difficulty выбрал недопустимый ход", chosen in legal)
        }
    }

    @Test
    fun everyDifficultySelectsOnlyLegalMovesForADouble() {
        val position = Position.initial()
        val dice = listOf(4, 4, 4, 4)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)
        assertTrue(legal.isNotEmpty())

        for (difficulty in 1..5) {
            val chosen = Bot.chooseMove(position, Side.BLACK, legal, dice, 0, difficulty)
            assertTrue("Уровень $difficulty выбрал недопустимый ход на дубле", chosen in legal)
        }
    }

    @Test
    fun expertRespectsTheSpecialFirstDoubleFromTheHead() {
        val position = Position.initial()
        val dice = listOf(4, 4, 4, 4)
        val legal = Rules.legalMoves(position, Side.WHITE, dice, 0, allowTwoFromHead = true)
        assertTrue(legal.isNotEmpty())

        val chosen = Bot.chooseMove(
            position, Side.WHITE, legal, dice, 0,
            difficulty = 5, allowTwoFromHead = true
        )
        assertTrue("Эксперт выбрал ход вне списка разрешённых первых ходов", chosen in legal)
    }

    @Test
    fun strategicLevelsAreDeterministicForTheSamePositionAndRoll() {
        val position = Position.initial()
        val dice = listOf(2, 5)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)

        for (difficulty in 3..5) {
            val first = Bot.chooseMove(position, Side.BLACK, legal, dice, 0, difficulty)
            val second = Bot.chooseMove(position, Side.BLACK, legal, dice, 0, difficulty)
            assertEquals("Уровень $difficulty должен давать повторяемый выбор", first, second)
        }
    }

    @Test
    fun allLevelsReturnLegalMovesForBothSides() {
        val position = Position.initial()
        for (side in Side.values()) {
            val dice = listOf(3, 6)
            val legal = Rules.legalMoves(position, side, dice, 0)
            assertTrue(legal.isNotEmpty())
            for (difficulty in 1..5) {
                val chosen = Bot.chooseMove(position, side, legal, dice, 0, difficulty)
                assertTrue("Сторона $side, уровень $difficulty: ход вне правил", chosen in legal)
            }
        }
    }

    @Test
    fun observedHumanStyleIsTrackedAndResetForANewGame() {
        Bot.resetOpponentStyle()
        assertEquals(0, Bot.opponentStyleSamples())

        val position = Position.initial()
        Bot.observeOpponentMove(position, Side.WHITE, Move(from = 0, to = 2, die = 2))
        Bot.observeOpponentMove(position, Side.WHITE, Move(from = 0, to = 3, die = 3))

        assertEquals(2, Bot.opponentStyleSamples())
        Bot.resetOpponentStyle()
        assertEquals(0, Bot.opponentStyleSamples())
    }
    @Test
    fun grandmasterHandlesBearingOffPositions() {
        val board = MutableList(24) { 0 }
        board[6] = -3
        board[7] = -2
        board[8] = -2
        board[18] = 3
        board[19] = 2
        board[20] = 2
        val position = Position(board, whiteOff = 8, blackOff = 8)
        val dice = listOf(1, 3)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)
        assertTrue("В эндшпиле должны быть легальные ходы", legal.isNotEmpty())

        val chosen = Bot.chooseMove(position, Side.BLACK, legal, dice, 0, difficulty = 5)
        assertTrue("Гроссмейстер выбрал ход вне правил в эндшпиле", chosen in legal)
    }

    @Test
    fun grandmasterChoosesImmediateWinningBearOff() {
        val board = MutableList(24) { 0 }
        board[12] = -15
        board[23] = 1
        val position = Position(board, whiteOff = 14)
        val dice = listOf(1, 2)
        val legal = Rules.legalMoves(position, Side.WHITE, dice, 0)
        assertTrue(legal.any { it.from == 23 && it.to == -1 })

        val chosen = Bot.chooseMove(position, Side.WHITE, legal, dice, 0, difficulty = 5)
        assertEquals("Гроссмейстер должен завершить партию при доступном выигрыше", -1, chosen.to)
    }

    @Test
    fun bundledOrionSnapshotUsesNardeAiOverflowEncoding() {
        val evaluator = javaClass.getResourceAsStream("/orion128.txt")?.bufferedReader()?.use {
            NeuralPositionEvaluator.deserialize(it.readText())
        } ?: error("Orion128 JVM test resource is missing")

        assertEquals(128, evaluator.hiddenSize())
        val points = MutableList(24) { 0 }
        points[Side.WHITE.head] = 4
        val position = Position(points)
        val modelFeatures = evaluator.encodePosition(position, Side.WHITE)
        val legacyFeatures = NeuralPositionEvaluator.encode(position, Side.WHITE)

        assertEquals(0.5f, modelFeatures[187], 0.0001f)
        assertEquals(1.0f, legacyFeatures[187], 0.0001f)
    }

    @Test
    fun terminalPositionsHaveExtremeValuesFromTheCorrectPerspective() {
        val evaluator = javaClass.getResourceAsStream("/orion128.txt")?.bufferedReader()?.use {
            NeuralPositionEvaluator.deserialize(it.readText())
        } ?: error("Orion128 JVM test resource is missing")

        val emptyBoard = MutableList(24) { 0 }
        val whiteWon = Position(emptyBoard, whiteOff = 15, blackOff = 0)
        val blackWon = Position(emptyBoard, whiteOff = 0, blackOff = 15)

        assertTrue(evaluator.diagnosticValue(whiteWon, Side.WHITE) > 0.9)
        assertTrue(evaluator.diagnosticValue(blackWon, Side.WHITE) < -0.9)
    }

    @Test
    fun orionLevelSixFallsBackToExpertAndStillReturnsLegalMove() {
        NeuralModelProvider.injectForTesting(null)
        val position = Position.initial()
        val dice = listOf(2, 5)
        val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)
        val chosen = Bot.chooseMove(position, Side.BLACK, legal, dice, 0, difficulty = 6)
        assertTrue("Fallback must return a legal move", chosen in legal)
    }

    @Test
    fun orionLevelSixSelectsARepeatableLegalFirstMove() {
        val evaluator = NeuralPositionEvaluator(hidden = 128, seed = 7128, nardeAiCompatibleEncoding = true)
        NeuralModelProvider.injectForTesting(evaluator)
        try {
            val position = Position.initial()
            val dice = listOf(2, 5)
            val legal = Rules.legalMoves(position, Side.BLACK, dice, 0)
            val first = Bot.chooseMove(position, Side.BLACK, legal, dice, 0, difficulty = 6)
            val second = Bot.chooseMove(position, Side.BLACK, legal, dice, 0, difficulty = 6)

            assertTrue("Orion128 must select a legal first move", first in legal)
            assertEquals("Orion128 must be deterministic for a fixed position and roll", first, second)
        } finally {
            NeuralModelProvider.injectForTesting(null)
        }
    }

    @Test
    fun orionLevelSixTakesAnImmediateWinningBearOff() {
        val evaluator = NeuralPositionEvaluator(hidden = 128, seed = 7129, nardeAiCompatibleEncoding = true)
        NeuralModelProvider.injectForTesting(evaluator)
        try {
            val board = MutableList(24) { 0 }
            board[12] = -15
            board[23] = 1
            val position = Position(board, whiteOff = 14)
            val dice = listOf(1, 2)
            val legal = Rules.legalMoves(position, Side.WHITE, dice, 0)

            val chosen = Bot.chooseMove(position, Side.WHITE, legal, dice, 0, difficulty = 6)

            assertTrue("The winning bear-off must be a legal candidate", legal.any { it.from == 23 && it.to == -1 })
            assertEquals("Orion128 must take an immediate game-winning bear-off", -1, chosen.to)
        } finally {
            NeuralModelProvider.injectForTesting(null)
        }
    }

}
