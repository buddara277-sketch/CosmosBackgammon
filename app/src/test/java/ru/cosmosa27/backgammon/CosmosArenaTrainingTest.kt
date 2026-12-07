package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Manual offline arena run. Not executed by ordinary CI.
 *
 * Example:
 * gradle testDebugUnitTest --tests ru.cosmosa27.backgammon.CosmosArenaTrainingTest \
 *   -Dcosmos.ai.arena.games=60 \
 *   -Dcosmos.ai.arena.initialModel=app/build/nardeai-student-models/cosmos-narde-mlp-128.txt
 */
class CosmosArenaTrainingTest {
    @Test
    fun trainCandidateInSelfPlayLeagueWhenRequested() {
        val games = System.getProperty("cosmos.ai.arena.games")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.ai.arena.games=N to run the offline arena", games > 0)

        val initialPath = System.getProperty("cosmos.ai.arena.initialModel")
        val initial = initialPath?.let { File(it).readText(Charsets.UTF_8) }
        val championPath = System.getProperty("cosmos.ai.arena.previousChampion")
        val champion = championPath?.let { File(it).readText(Charsets.UTF_8) }

        val report = CosmosArenaTrainer.train(
            config = CosmosArenaTrainer.Config(
                games = games,
                seed = System.getProperty("cosmos.ai.arena.seed")?.toIntOrNull() ?: 20261210,
                maxTurnsPerGame = System.getProperty("cosmos.ai.arena.maxTurns")?.toIntOrNull() ?: 700,
                hidden = System.getProperty("cosmos.ai.arena.hidden")?.toIntOrNull() ?: 128,
                searchDepth = System.getProperty("cosmos.ai.arena.searchDepth")?.toIntOrNull() ?: 1,
                teacherPlies = System.getProperty("cosmos.ai.arena.teacherPlies")?.toIntOrNull() ?: 2,
                lambda = System.getProperty("cosmos.ai.arena.lambda")?.toDoubleOrNull() ?: 0.70,
                learningRate = System.getProperty("cosmos.ai.arena.learningRate")?.toDoubleOrNull() ?: 0.00015
            ),
            initialModelSnapshot = initial,
            previousChampionSnapshot = champion
        )

        val output = File("build/cosmos-ai-arena/cosmos-arena-candidate.txt")
        output.parentFile?.mkdirs()
        output.writeText(report.modelSnapshot, Charsets.UTF_8)
        val summary = File("build/cosmos-ai-arena/cosmos-arena-report.txt")
        summary.writeText(
            listOf(
                "COSMOS AI ARENA",
                "completed=${report.completedGames}/${report.requestedGames}",
                "positions=${report.positions}",
                "learner_positions=${report.learnerPositions}",
                "self_play=${report.selfPlayGames}",
                "vs_bot5=${report.bot5Games}",
                "vs_search_teacher=${report.searchTeacherGames}",
                "vs_previous_champion=${report.previousChampionGames}",
                "white_wins=${report.whiteWins}",
                "black_wins=${report.blackWins}",
                "average_turns=${report.averageTurns}",
                "training_mse=${report.meanSquaredTrainingError}",
                "initialized_from_checkpoint=${report.initializedFromCheckpoint}",
                "candidate=${output.absolutePath}"
            ).joinToString("\n"),
            Charsets.UTF_8
        )

        println(summary.readText(Charsets.UTF_8))
        assertTrue(report.completedGames > 0)
        assertTrue(report.learnerPositions > 0)
        assertTrue(output.isFile && output.length() > 0)
    }
}
