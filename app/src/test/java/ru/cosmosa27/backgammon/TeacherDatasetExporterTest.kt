package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/** Opt-in export; ordinary unit-test runs skip this potentially expensive dataset generation. */
class TeacherDatasetExporterTest {
    @Test
    fun exportAliceTeacherDatasetWhenRequested() {
        val requested = System.getProperty("cosmos.alice.dataset.positions")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.alice.dataset.positions=1200 to export the dataset", requested > 0)

        val seed = System.getProperty("cosmos.alice.dataset.seed")?.toIntOrNull() ?: 20261208
        val maxGames = System.getProperty("cosmos.alice.dataset.maxGames")?.toIntOrNull() ?: 1000
        val maxTurns = System.getProperty("cosmos.alice.dataset.maxTurns")?.toIntOrNull() ?: 700
        val sampleEvery = System.getProperty("cosmos.alice.dataset.sampleEvery")?.toIntOrNull() ?: 2
        val teacherPlies = System.getProperty("cosmos.alice.dataset.teacherPlies")?.toIntOrNull() ?: 2

        val report = TeacherDatasetExporter.generateCsv(
            requestedPositions = requested,
            seed = seed,
            maxGames = maxGames,
            maxTurnsPerGame = maxTurns,
            sampleEveryTurns = sampleEvery,
            teacherPlies = teacherPlies
        )

        val directory = File("build/alice-teacher-dataset")
        directory.mkdirs()
        val csvFile = File(directory, "alice-teacher-dataset.csv")
        csvFile.writeText(report.csv, Charsets.UTF_8)

        val summary = buildString {
            appendLine("COSMOS ALICE TEACHER DATASET")
            appendLine("requestedPositions=$requested")
            appendLine("exportedRows=" + report.rows)
            appendLine("completedGames=" + report.completedGames)
            appendLine("unfinishedGames=" + report.unfinishedGames)
            appendLine("openingRows=" + report.openingRows)
            appendLine("middleRows=" + report.middleRows)
            appendLine("endgameRows=" + report.endgameRows)
            appendLine("seed=$seed")
            appendLine("teacherPlies=$teacherPlies")
            appendLine("target=LongNardeSearchTeacher probability [0,1]")
            appendLine("outcome=actual winner from side-to-move perspective (1 win, 0 loss)")
            appendLine("splitKey=game_id")
            appendLine("csvBytes=" + csvFile.length())
        }
        File(directory, "alice-teacher-dataset-report.txt").writeText(summary, Charsets.UTF_8)
        println(summary)

        assertTrue("CSV must contain header and at least one row", report.rows > 0)
        assertTrue("CSV must contain all 194 feature columns", report.csv.startsWith(
            (0 until NeuralPositionEvaluator.INPUTS).joinToString(",") { "feature_$it" }
        ))
        assertTrue("CSV file must be written", csvFile.isFile && csvFile.length() > 0)
    }
}
