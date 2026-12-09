package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

class CosmosTitleChampionshipTest {
    @Test
    fun runsConfiguredFivePlayerChampionshipAndPersistsEveryRound() {
        val rounds = System.getProperty("cosmos.championship.rounds")?.toIntOrNull() ?: 0
        assumeTrue(
            "Full championship is opt-in. Set -Dcosmos.championship.rounds=N to run it.",
            rounds > 0
        )
        require(rounds in 1..100) { "Championship rounds must be between 1 and 100" }

        val repositoryRoot = findRepositoryRoot()
        val modelDirectory = File(repositoryRoot, "app/build/nardeai-student-models")
        val files = mapOf(
            CosmosTitleChampionship.Agent.NOVA64 to File(modelDirectory, "cosmos-narde-mlp-64.txt"),
            CosmosTitleChampionship.Agent.ORION128 to File(modelDirectory, "cosmos-narde-mlp-128.txt"),

            CosmosTitleChampionship.Agent.AIKA256 to File(modelDirectory, "cosmos-narde-mlp-256.txt")
        )
        for ((agent, file) in files) {
            assertTrue("${agent.title} snapshot is missing: ${file.absolutePath}", file.isFile)
        }

        val alice64 = findRepositoryFile("models/alice/cosmos-narde-mlp-v2-logit.txt")
        val snapshots = files.mapValues { (_, file) -> file.readText() }
        val maxTurns = System.getProperty("cosmos.championship.maxTurns")?.toIntOrNull() ?: 700
        val outputDirectory = File(repositoryRoot, "app/build/cosmos-championship")
        check(outputDirectory.mkdirs() || outputDirectory.isDirectory)

        val report = CosmosTitleChampionship.run(
            snapshots = snapshots,
            alice64Snapshot = alice64.readText(),
            rounds = rounds,
            seed = 20261209,
            maxTurnsPerGame = maxTurns,
            onRoundCompleted = { partial ->
                File(outputDirectory, "cosmos-championship-progress.txt").writeText(partial)
            }
        )

        assertEquals(rounds * CosmosChampionshipLedger.GAMES_PER_ROUND, report.completedGames)
        assertEquals(rounds, report.rounds.size)
        assertEquals(5, CosmosChampionshipLedger.CONTESTANTS.size)
        assertTrue(report.judgeScores.containsKey(CosmosTitleChampionship.Agent.BOT5_BASELINE))
        assertTrue(report.judgeScores.containsKey(CosmosTitleChampionship.Agent.ALICE64))
        assertTrue(report.asText().contains("Alice64"))
        assertTrue(!report.asText().contains("Alice-Train"))

        val reportFile = File(outputDirectory, "cosmos-championship-report.txt")
        reportFile.writeText(report.asText())
        println(report.asText())
        assertTrue("Championship report must be saved", reportFile.isFile && reportFile.length() > 0)
    }

    private fun findRepositoryRoot(): File {
        var current: File? = File(System.getProperty("user.dir")).canonicalFile
        while (current != null) {
            if (File(current, "settings.gradle.kts").isFile) return current
            current = current.parentFile
        }
        error("Repository root not found from the test working directory")
    }

    private fun findRepositoryFile(relativePath: String): File {
        val candidate = File(findRepositoryRoot(), relativePath)
        check(candidate.isFile) { "Required repository file not found: ${candidate.absolutePath}" }
        return candidate
    }
}
