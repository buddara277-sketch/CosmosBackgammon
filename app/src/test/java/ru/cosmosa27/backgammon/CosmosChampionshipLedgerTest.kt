package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CosmosChampionshipLedgerTest {
    @Test
    fun recordsTitlesDefencesAndReignDuration() {
        val ledger = CosmosChampionshipLedger.start("Bot5")
        assertEquals(1200L, CosmosChampionshipLedger.TOTAL_GAMES)
        assertEquals(50, CosmosChampionshipLedger.GAMES_PER_ROUND)
        assertEquals(24, CosmosChampionshipLedger.TOTAL_ROUNDS)

        ledger.recordRound(50, 50, "Orion128")
        ledger.recordRound(100, 50, "Orion128")
        val dethronedOrion = ledger.recordRound(150, 50, "Aika256")
        assertEquals(100L, dethronedOrion.previousChampionReignGames)
        assertEquals(0L, dethronedOrion.newChampionCurrentReignGames)

        val counts = ledger.counts().associateBy { it.model }
        val bot5 = counts.getValue("Bot5")
        assertEquals(1, bot5.titles)
        assertEquals(50L, bot5.gamesHeldAsChampion)
        assertEquals(50L, bot5.longestReignGames)
        assertFalse(bot5.currentlyChampion)

        val orion = counts.getValue("Orion128")
        assertEquals(1, orion.titles)
        assertEquals(1, orion.successfulDefences)
        assertEquals(100L, orion.gamesHeldAsChampion)
        assertEquals(100L, orion.longestReignGames)

        val aika = counts.getValue("Aika256")
        assertEquals(1, aika.titles)
        assertEquals(0L, aika.currentReignGames)
        assertTrue(aika.currentlyChampion)
    }

    @Test
    fun exportsPerRoundHistoryAndChampionStatistics() {
        val ledger = CosmosChampionshipLedger.start("Bot5")
        ledger.recordRound(50, 50, "Bot5")
        val report = ledger.asText()
        assertTrue(report.contains("totalGames=50"))
        assertTrue(report.contains("Bot5"))
        assertTrue(report.contains("gamesHeld=50"))
        assertTrue(report.contains("DEFENDED"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsIncorrectRoundSize() {
        CosmosChampionshipLedger.start("Bot5").recordRound(40, 40, "Nova64")
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsSkippedOrRepeatedGameCounts() {
        CosmosChampionshipLedger.start("Bot5").recordRound(100, 50, "Nova64")
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsMoreThan1200Games() {
        val ledger = CosmosChampionshipLedger.start("Bot5")
        repeat(24) { round ->
            val total = (round + 1L) * 50L
            ledger.recordRound(total, 50, "Bot5")
        }
        ledger.recordRound(1250, 50, "Bot5")
    }
}
