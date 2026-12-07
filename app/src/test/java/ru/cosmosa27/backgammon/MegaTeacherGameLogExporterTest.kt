package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MegaTeacherGameLogExporterTest {
    @Test fun emitsOneProvenanceCompleteJsonRecordPerCapturedTurn() {
        val provenance = MegaTeacherGameLogExporter.GameProvenance("game-\"42\"", "self_play", "branch/test", "cosmos-test", "abc123", "Bot-5", "Bot-4", 1234L, "WHITE_WIN", true)
        val position = Position.initial()
        val turns = listOf(
            MegaTeacherGameLogExporter.CapturedTurn(0, position, Side.WHITE, listOf(6, 3), 0, false),
            MegaTeacherGameLogExporter.CapturedTurn(1, position, Side.BLACK, listOf(4, 4, 4, 4), 1, true)
        )
        val lines = MegaTeacherGameLogExporter.encodeCompletedGame(provenance, turns)
        assertEquals(2, lines.size)
        assertTrue(lines[0].startsWith("{\"schema\":\"cosmos_mega_teacher_turn_v1\""))
        assertTrue(lines[0].contains("\"gameId\":\"game-\\\"42\\\"\""))
        assertTrue(lines[0].contains("\"sourceCommit\":\"abc123\""))
        assertTrue(lines[0].contains("\"sideToMove\":\"WHITE\""))
        assertTrue(lines[0].contains("\"dice\":[6,3]"))
        assertTrue(lines[1].contains("\"sideToMove\":\"BLACK\""))
        assertTrue(lines[1].contains("\"dice\":[4,4,4,4]"))
        assertTrue(lines[1].contains("\"allowTwoFromHead\":true"))
    }

    @Test(expected = IllegalArgumentException::class) fun rejectsUnfinishedGames() {
        val provenance = MegaTeacherGameLogExporter.GameProvenance("unfinished", "self_play", "test", "test", "abc", "w", "b", 1L, "WHITE_WIN", false)
        val turn = MegaTeacherGameLogExporter.CapturedTurn(0, Position.initial(), Side.WHITE, listOf(1, 2), 0, false)
        MegaTeacherGameLogExporter.encodeCompletedGame(provenance, listOf(turn))
    }
}
