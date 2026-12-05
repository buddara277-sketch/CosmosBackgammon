package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Opt-in 100-game paired benchmark against levels 1-5 and neural self-play. */
class PairedTournamentTest {
    @Test
    fun compareNeuralAgainstEveryLevelAndItselfWhenRequested() {
        val games = System.getProperty("cosmos.neural.tournament.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.neural.tournament.games=100 to run the tournament", games > 0)

        val modelFile = File("build/neural-training/cosmos-narde-mlp.txt")
        assertTrue("Trained model is missing: ${modelFile.absolutePath}", modelFile.isFile)
        val model = modelFile.readText()
        val seed = System.getProperty("cosmos.neural.tournament.seed")?.toIntOrNull() ?: 20261206
        val maxTurns = System.getProperty("cosmos.neural.tournament.maxTurns")?.toIntOrNull() ?: 700
        val summaries = mutableListOf<String>()

        for (difficulty in 1..5) {
            val report = PairedTournament.run(
                modelSnapshot = model,
                games = games,
                seed = seed + difficulty * 100003,
                maxTurnsPerGame = maxTurns,
                opponentDifficulty = difficulty
            )
            assertEquals("All games vs level $difficulty must finish", games, report.completedGames)
            summaries += summary("NEURAL vs LEVEL $difficulty", report)
        }

        val selfPlay = PairedTournament.run(
            modelSnapshot = model,
            games = games,
            seed = seed + 900001,
            maxTurnsPerGame = maxTurns,
            selfPlay = true
        )
        assertEquals("All neural self-play games must finish", games, selfPlay.completedGames)
        summaries += summary("NEURAL vs ITSELF", selfPlay)

        val output = summaries.joinToString("\\n\\n")
        println(output)
        val reportFile = File("build/neural-training/neural-tournament-report.txt")
        reportFile.parentFile?.mkdirs()
        reportFile.writeText(output)
        assertTrue("Tournament report must not be empty", output.isNotBlank())
    }

    private fun summary(label: String, report: PairedTournament.Report): String = buildString {
        appendLine(label)
        appendLine("games=${report.games}")
        appendLine("completed=${report.completedGames}")
        appendLine("neuralSeatWins=${report.neuralWins}")
        appendLine("opponentSeatWins=${report.baselineWins}")
        appendLine("neuralWhiteWins=${report.neuralWhiteWins}")
        appendLine("neuralBlackWins=${report.neuralBlackWins}")
        appendLine("neuralMars=${report.neuralMars}")
        appendLine("neuralHomeMars=${report.neuralHomeMars}")
        appendLine("neuralCox=${report.neuralCox}")
        appendLine("averageTurns=${report.averageTurns}")
        appendLine("colorsSwapped=true")
        appendLine("sameDiceSeedsPerPair=true")
    }
}
