package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MegaTeacherGameLogExporterTest {
    @Test fun emitsCanonicalAnalysisReadyJsonWithEveryLegalFullTurnCandidate() {
        val provenance = MegaTeacherGameLogExporter.GameProvenance(
            "game-\"42\"", "self_play", "branch/test", "cosmos-test", "abc123",
            "Bot-5", "Bot-4", 1234L, "WHITE_WIN", true
        )
        val initial = Position.initial()
        val endgameBoard = MutableList(24) { 0 }
        endgameBoard[23] = 15
        endgameBoard[11] = -15
        val endgame = Position(endgameBoard, 0, 0)
        val turns = listOf(
            MegaTeacherGameLogExporter.CapturedTurn(0, initial, Side.WHITE, listOf(6, 3), 0, false),
            MegaTeacherGameLogExporter.CapturedTurn(1, initial, Side.BLACK, listOf(4, 4, 4, 4), 1, true),
            MegaTeacherGameLogExporter.CapturedTurn(2, endgame, Side.WHITE, listOf(5, 6), 0, false)
        )
        val lines = MegaTeacherGameLogExporter.encodeCompletedGame(provenance, turns)
        assertEquals(3, lines.size)
        assertTrue(lines[0].startsWith("{\"game\":"))
        assertTrue(lines[0].contains("\"schema\":\"cosmos-mega-teacher-jsonl\""))
        assertTrue(lines[0].contains("\"game_id\":\"game-\\\"42\\\"\""))
        assertTrue(lines[0].contains("\"source_commit\":\"abc123\""))
        assertTrue(lines[0].contains("\"side_to_move\":\"WHITE\""))
        assertTrue(lines[0].contains("\"candidates\":["))
        assertTrue(lines[0].contains("\"candidate_id\":"))
        assertTrue(lines[1].contains("\"side_to_move\":\"BLACK\""))
        assertTrue(lines[1].contains("\"dice\":[4,4,4,4]"))
        assertTrue(lines[2].contains("\"to_point\":24")) {
            "borne-off destination must use interchange value 24"
        }
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsUnfinishedGames() {
        val provenance = MegaTeacherGameLogExporter.GameProvenance(
            "unfinished", "self_play", "test", "test", "abc", "w", "b", 1L,
            "WHITE_WIN", false
        )
        val turn = MegaTeacherGameLogExporter.CapturedTurn(
            0, Position.initial(), Side.WHITE, listOf(1, 2), 0, false
        )
        MegaTeacherGameLogExporter.encodeCompletedGame(provenance, listOf(turn))
    }
}
