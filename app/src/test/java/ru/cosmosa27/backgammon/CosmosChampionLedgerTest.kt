package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CosmosChampionLedgerTest {
    @Test
    fun countsNewChampionsAndSuccessfulDefencesSeparately() {
        val ledger = CosmosChampionLedger.start("Bot5")

        val first = ledger.recordCheckpoint(1000, "Orion128")
        assertEquals(CosmosChampionLedger.Result.NEW_CHAMPION, first.result)

        val second = ledger.recordCheckpoint(2000, "Orion128")
        assertEquals(CosmosChampionLedger.Result.DEFENDED, second.result)

        val third = ledger.recordCheckpoint(3000, "Aika256")
        assertEquals(CosmosChampionLedger.Result.NEW_CHAMPION, third.result)

        val counts = ledger.counts().associateBy { it.model }
        assertEquals(1, counts.getValue("Bot5").titles)
        assertEquals(0, counts.getValue("Bot5").successfulDefences)
        assertEquals(1, counts.getValue("Orion128").titles)
        assertEquals(1, counts.getValue("Orion128").successfulDefences)
        assertEquals(1, counts.getValue("Aika256").titles)
        assertTrue(counts.getValue("Aika256").currentlyChampion)
        assertFalse(counts.getValue("Orion128").currentlyChampion)
    }

    @Test
    fun persistsAndRestoresChampionHistory() {
        val ledger = CosmosChampionLedger.start("Bot5")
        ledger.recordCheckpoint(1000, "Nova64")
        ledger.recordCheckpoint(2000, "Nova64")

        val restored = CosmosChampionLedger.deserialize(ledger.serialize())

        assertEquals(2000L, restored.totalGames)
        assertEquals("Nova64", restored.champion)
        assertEquals(3, restored.history().size)
        assertEquals(1, restored.counts().single { it.model == "Nova64" }.titles)
        assertEquals(1, restored.counts().single { it.model == "Nova64" }.successfulDefences)
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonThousandGameCheckpoint() {
        CosmosChampionLedger.start("Bot5").recordCheckpoint(999, "Orion128")
    }

    @Test(expected = IllegalArgumentException::class)
    fun rejectsNonIncreasingCheckpoint() {
        val ledger = CosmosChampionLedger.start("Bot5")
        ledger.recordCheckpoint(1000, "Nova64")
        ledger.recordCheckpoint(1000, "Orion128")
    }
}
