package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Opt-in benchmark; run after downloading the 400-game model artifact. */
class PairedTournamentTest {
    @Test
    fun compareTrainedNeuralAgainstCurrentLevelFiveWhenRequested() {
        val games = System.getProperty("cosmos.neural.tournament.games")?.toIntOrNull() ?: 0
        assumeTrue(
            "Set -Dcosmos.neural.tournament.games=400 to run the paired tournament",
            games > 0
        )

        val modelFile = File("build/neural-training/cosmos-narde-mlp.txt")
        assertTrue("Trained model artifact is missing: ${modelFile.absolutePath}", modelFile.isFile)
        val report = PairedTournament.run(
            modelSnapshot = modelFile.readText(),
            games = games,
            seed = System.getProperty("cosmos.neural.tournament.seed")?.toIntOrNull() ?: 20261206,
            maxTurnsPerGame = System.getProperty("cosmos.neural.tournament.maxTurns")
                ?.toIntOrNull() ?: 700
        )

        val summary = buildString {
            appendLine("COSMOS NEURAL PAIRED TOURNAMENT")
            appendLine("games=${report.games}")
            appendLine("completed=${report.completedGames}")
            appendLine("neuralWins=${report.neuralWins}")
            appendLine("level5Wins=${report.baselineWins}")
            appendLine("neuralWinRate=${report.neuralWins.toDouble() / report.completedGames}")
            appendLine("neuralWhiteWins=${report.neuralWhiteWins}")
            appendLine("neuralBlackWins=${report.neuralBlackWins}")
            appendLine("neuralMars=${report.neuralMars}")
            appendLine("neuralHomeMars=${report.neuralHomeMars}")
            appendLine("neuralCox=${report.neuralCox}")
            appendLine("averageTurns=${report.averageTurns}")
            appendLine("colorsSwapped=true")
            appendLine("sameDiceSeedsPerPair=true")
        }
        println(summary)
        val reportFile = File("build/neural-training/neural-tournament-report.txt")
        reportFile.parentFile?.mkdirs()
        reportFile.writeText(summary)

        assertEquals("All requested games must finish", games, report.completedGames)
        assertTrue("Tournament must contain games", report.neuralWins + report.baselineWins > 0)
    }
}
