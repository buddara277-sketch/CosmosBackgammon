package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CosmosChampionshipLedgerTest {
    @Test
    fun recordsTitlesDefencesAndReignDuration() {
        val ledger = CosmosChampionshipLedger.start()
        assertEquals(1200L, CosmosChampionshipLedger.TOTAL_GAMES)
        assertEquals(40, CosmosChampionshipLedger.GAMES_PER_ROUND)
        assertEquals(30, CosmosChampionshipLedger.TOTAL_ROUNDS)
        assertEquals(5, CosmosChampionshipLedger.CONTESTANTS.size)
        assertTrue(CosmosChampionshipLedger.CONTESTANTS.contains("Alice64"))
        assertFalse(CosmosChampionshipLedger.CONTESTANTS.contains("Alice-Train"))
        assertTrue(CosmosChampionshipLedger.CONTESTANTS.contains("Bot5 Pro"))

        ledger.recordRound(40, 40, "Orion128")
        ledger.recordRound(80, 40, "Orion128")
        val dethronedOrion = ledger.recordRound(120, 40, "Aika256")
        assertEquals(80L, dethronedOrion.previousChampionReignGames)
        assertEquals(0L, dethronedOrion.newChampionCurrentReignGames)

        val counts = ledger.counts().associateBy { it.model }
        val bot5Pro = counts.getValue("Bot5 Pro")
        assertEquals(1, bot5Pro.titles)
        assertEquals(40L, bot5Pro.gamesHeldAsChampion)
        assertEquals(40L, bot5Pro.longestReignGames)
        assertFalse(bot5Pro.currentlyChampion)

        val orion = counts.getValue("Orion128")
        assertEquals(1, orion.titles)
        assertEquals(1, orion.successfulDefences)
        assertEquals(80L, orion.gamesHeldAsChampion)
        assertEquals(80L, orion.longestReignGames)

        val aika = counts.getValue("Aika256")
        assertEquals(1, aika.titles)
        assertEquals(0L, aika.currentReignGames)
        assertTrue(aika.currentlyChampion)
        assertEquals(5, counts.size)
    }

    @Test
    fun exportsPerRoundHistoryAndChampionStatistics() {
        val ledger = CosmosChampionshipLedger.start()
        ledger.recordRound(40, 40, "Bot5 Pro")
        val report = ledger.asText()
        assertTrue(report.contains("totalGames=40"))
        assertTrue(report.contains("totalRounds=30"))
        assertTrue(report.contains("gamesPerRound=40"))
        assertTrue(report.contains("Bot5 Pro"))
        assertTrue(report.contains("gamesHeld=40"))
        assertTrue(report.contains("DEFENDED"))
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsIncorrectRoundSize() {
        CosmosChampionshipLedger.start().recordRound(50, 50, "Nova64")
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsSkippedOrRepeatedGameCounts() {
        CosmosChampionshipLedger.start().recordRound(80, 40, "Nova64")
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsMoreThan1200Games() {
        val ledger = CosmosChampionshipLedger.start()
        repeat(30) { round ->
            val total = (round + 1L) * 40L
            ledger.recordRound(total, 40, "Bot5 Pro")
        }
        ledger.recordRound(1240, 40, "Bot5 Pro")
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonParticipantAsChampion() {
        CosmosChampionshipLedger.start().recordRound(40, 40, "Bot5")
    }
}
