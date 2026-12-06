package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Final paired round-robin: Bot 1, Bot 5, frozen 64x64, trained 128x128 and Alice 64x64 ensemble. */
class FourContestantTournamentTest {
    @Test
    fun runFiveContestantTournamentWhenRequested() {
        val pairs = System.getProperty("cosmos.four.tournament.pairs")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.four.tournament.pairs=200 to run the final tournament", pairs > 0)

        val directory = File("build/neural-training-128")
        val controlFile = File(directory, "control/cosmos-narde-mlp.txt")
        val model128File = File(directory, "cosmos-narde-mlp-v2.txt")
        val aliceRelativePath = "models/alice/cosmos-narde-mlp-v2-logit.txt"
        val aliceFile = listOf(File("../" + aliceRelativePath), File(aliceRelativePath))
            .firstOrNull { it.isFile } ?: File("../" + aliceRelativePath)
        assertTrue("Frozen 64x64 control model is missing", controlFile.isFile)
        assertTrue("Trained 128x128 model is missing", model128File.isFile)
        assertTrue("Alice 64x64 ensemble model is missing", aliceFile.isFile)

        val seed = System.getProperty("cosmos.four.tournament.seed")?.toIntOrNull() ?: 20261209
        val maxTurns = System.getProperty("cosmos.four.tournament.maxTurns")?.toIntOrNull() ?: 700
        val report = FourContestantTournament.run(
            neural64Snapshot = controlFile.readText(),
            neural128Snapshot = model128File.readText(),
            aliceSnapshot = aliceFile.readText(),
            pairsPerMatchup = pairs,
            seed = seed,
            maxTurnsPerGame = maxTurns
        )
        val expectedGames = pairs * 2 * 10
        assertEquals("All ten matchups must be included", 10, report.matchups.size)
        assertEquals("Every paired game must finish", expectedGames, report.completedGames)

        val reportFile = File(directory, "five-contestant-tournament-report.txt")
        reportFile.writeText(report.asText())
        println(report.asText())
        assertTrue("Tournament report must be saved", reportFile.isFile && reportFile.length() > 0)
    }
}
