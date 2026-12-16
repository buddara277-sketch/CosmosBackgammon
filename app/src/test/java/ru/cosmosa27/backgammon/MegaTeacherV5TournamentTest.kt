package ru.cosmosa27.backgammon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Paired 4-game shard: frozen V5 depth-2 versus the same V5 plus Mega Teacher root reranking. */
class MegaTeacherV5TournamentTest {
    @Test
    fun comparesV5PlusMegaTeacherAgainstFrozenV5AtDepth2() {
        val games = System.getProperty("cosmos.mega.teacher.matchGames")?.toIntOrNull() ?: System.getenv("COSMOS_MEGA_TEACHER_MATCH_GAMES")?.toIntOrNull() ?: 0
        assumeTrue("Set cosmos.mega.teacher.matchGames to run the separate paired screening", games > 0)
        require(games == 4) { "Each resumable Mega Teacher tournament shard is fixed at four games" }

        val v5Path = System.getProperty("cosmos.mega.teacher.v5Snapshot") ?: System.getenv("COSMOS_MEGA_TEACHER_V5_SNAPSHOT")
            ?: error("Frozen V5 checkpoint path is required")
        val teacherPath = System.getProperty("cosmos.mega.teacher.teacherSnapshot") ?: System.getenv("COSMOS_MEGA_TEACHER_TEACHER_SNAPSHOT")
            ?: error("Exported Mega Teacher model path is required")
        val v5File = File(v5Path)
        val teacherFile = File(teacherPath)
        assertTrue("Frozen V5 checkpoint is missing: ${v5File.absolutePath}", v5File.isFile)
        assertTrue("Exported Mega Teacher model is missing: ${teacherFile.absolutePath}", teacherFile.isFile)

        val seed = System.getProperty("cosmos.mega.teacher.matchSeed")?.toIntOrNull() ?: System.getenv("COSMOS_MEGA_TEACHER_MATCH_SEED")?.toIntOrNull() ?: 20261223
        val shard = System.getProperty("cosmos.mega.teacher.matchShard")?.toIntOrNull()
            ?: System.getenv("COSMOS_MEGA_TEACHER_MATCH_SHARD")?.toIntOrNull()
            ?: error("Explicit Mega Teacher tournament shard index is required")
        require(shard in 0..24) { "Shard index must be between 0 and 24" }
        val maxTurns = System.getProperty("cosmos.mega.teacher.matchMaxTurns")?.toIntOrNull() ?: System.getenv("COSMOS_MEGA_TEACHER_MATCH_MAX_TURNS")?.toIntOrNull() ?: 700
        val weight = System.getProperty("cosmos.mega.teacher.teacherWeight")?.toDoubleOrNull() ?: System.getenv("COSMOS_MEGA_TEACHER_WEIGHT")?.toDoubleOrNull() ?: 0.10
        require(weight in 0.0..1.0)

        val report = PairedTournament.runMegaTeacherAgainstV5(
            v5Snapshot = v5File.readText().trim(),
            teacherSnapshot = teacherFile.readText().trim(),
            games = games,
            seed = seed,
            maxTurnsPerGame = maxTurns,
            searchDepth = 2,
            teacherWeight = weight,
        )
        assertEquals("All games in this paired shard must complete", games, report.completedGames)

        val text = buildString {
            appendLine("FROZEN V5 DEPTH-2 vs FROZEN V5 DEPTH-2 + MEGA TEACHER")
            appendLine("purpose=100_game_screening_only")
            appendLine("shard=$shard")
            appendLine("championPromotionAuthorized=false")
            appendLine("games=${report.games}")
            appendLine("completed=${report.completedGames}")
            appendLine("candidateWins=${report.candidateWins}")
            appendLine("v5Wins=${report.orionWins}")
            appendLine("candidateWinRate=${report.winRate}")
            appendLine("wilsonLower95=${report.confidenceLower95}")
            appendLine("qualifiesAsChampion=${report.qualifiesAsChampion}")
            appendLine("candidateWhiteWins=${report.candidateWhiteWins}")
            appendLine("candidateBlackWins=${report.candidateBlackWins}")
            appendLine("tiedPairs=${report.tiedPairs}")
            appendLine("decisivePairs=${report.decisivePairs}")
            appendLine("pairedSeeds=true")
            appendLine("colorSwap=true")
            appendLine("searchDepth=2")
            appendLine("teacherWeight=$weight")
            appendLine("sameV5EvaluatorForBoth=true")
            appendLine("maxTurns=$maxTurns")
            appendLine("averageTurns=${report.averageTurns}")
        }
        // Gradle executes Android unit tests with the app module as user.dir.
        // Write reports to the repository workspace so workflow verification,
        // artifact upload, and aggregation all consume the same canonical path.
        val workspace = System.getenv("GITHUB_WORKSPACE")?.let(::File)
            ?: File("..").canonicalFile
        val reportDirectory = System.getenv("COSMOS_MEGA_TEACHER_REPORT_DIR")
            ?.let(::File)
            ?: File(workspace, "build/mega-teacher-training")
        reportDirectory.mkdirs()
        File(reportDirectory, "mega-teacher-v5-match-shard-$shard.txt").writeText(text)
        println(text)
    }
}
