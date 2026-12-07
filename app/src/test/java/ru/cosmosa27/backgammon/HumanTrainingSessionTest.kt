package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Test

class HumanTrainingSessionTest {
    @Test
    fun recordsPositionCandidatesChosenMovesAndFinalOutcome() {
        val position = Position.initial()
        val dice = listOf(2, 3)
        val paths = Rules.legalMovePaths(position, Side.WHITE, dice, 0, false)
        val chosen = paths.first()

        val session = HumanTrainingSession(
            gameId = "test-game",
            startedAtEpochMs = 123L
        )
        session.beginTurn(position, Side.WHITE, dice, paths)
        session.recordChosenMoves(chosen)
        session.completeTurn()

        val json = session.toJsonLine(
            winner = Side.WHITE,
            resultType = GameResultType.ORDINARY,
            completedGame = true
        )

        assertTrue(json.contains("\"schema\":\"cosmos-human-games-v1\""))
        assertTrue(json.contains("\"game_id\":\"test-game\""))
        assertTrue(json.contains("\"turn_count\":1"))
        assertTrue(json.contains("\"legal_paths\":["))
        assertTrue(json.contains("\"chosen_moves\":["))
        assertTrue(json.contains("\"outcome\":1"))
        assertTrue(json.contains("\"completed\":true"))
    }

    @Test
    fun incompleteSessionKeepsUnknownOutcome() {
        val position = Position.initial()
        val dice = listOf(1, 2)
        val paths = Rules.legalMovePaths(position, Side.BLACK, dice, 0, false)
        val session = HumanTrainingSession("partial-game", 456L)

        session.beginTurn(position, Side.BLACK, dice, paths)
        session.recordChosenMoves(paths.first())
        val json = session.toJsonLine(null, null, completedGame = false)

        assertTrue(json.contains("\"completed\":false"))
        assertTrue(json.contains("\"winner\":null"))
        assertTrue(json.contains("\"outcome\":null"))
    }
}
