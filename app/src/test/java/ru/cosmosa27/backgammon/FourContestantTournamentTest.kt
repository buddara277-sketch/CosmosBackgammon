package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Final paired round-robin: Bot 1, Bot 5, frozen 64x64 and trained 128x128. */
class FourContestantTournamentTest {
    @Test
    fun runFourContestantTournamentWhenRequested() {
        val pairs = System.getProperty("cosmos.four.tournament.pairs")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.four.tournament.pairs=200 to run the final tournament", pairs > 0)

        val directory = File("build/neural-training-128")
        val controlFile = File(directory, "control/cosmos-narde-mlp.txt")
        val model128File = File(directory, "cosmos-narde-mlp-v2.txt")
        assertTrue("Frozen 64x64 control model is missing", controlFile.isFile)
        assertTrue("Trained 128x128 model is missing", model128File.isFile)

        val seed = System.getProperty("cosmos.four.tournament.seed")?.toIntOrNull() ?: 20261209
        val maxTurns = System.getProperty("cosmos.four.tournament.maxTurns")?.toIntOrNull() ?: 700
        val report = FourContestantTournament.run(
            neural64Snapshot = controlFile.readText(),
            neural128Snapshot = model128File.readText(),
            pairsPerMatchup = pairs,
            seed = seed,
            maxTurnsPerGame = maxTurns
        )
        val expectedGames = pairs * 2 * 6
        assertEquals("All six matchups must be included", 6, report.matchups.size)
        assertEquals("Every paired game must finish", expectedGames, report.completedGames)

        val reportFile = File(directory, "four-contestant-tournament-report.txt")
        reportFile.writeText(report.asText())
        println(report.asText())
        assertTrue("Tournament report must be saved", reportFile.isFile && reportFile.length() > 0)
    }
}
