package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Separate opt-in position export for Cosmos 64/128 NardeAI distillation.
 * It writes to its own directory and never reuses or overwrites the Alice artifact.
 */
class NardeAiStudentDatasetExporterTest {
    @Test
    fun exportNardeAiStudentPositionsWhenRequested() {
        val requested = System.getProperty("cosmos.nardeai.student.dataset.positions")?.toIntOrNull() ?: 0
        assumeTrue(
            "Set -Dcosmos.nardeai.student.dataset.positions=3000 to export student positions",
            requested > 0
        )

        val seed = System.getProperty("cosmos.nardeai.student.dataset.seed")?.toIntOrNull() ?: 20261209
        val maxGames = System.getProperty("cosmos.nardeai.student.dataset.maxGames")?.toIntOrNull() ?: 2000
        val maxTurns = System.getProperty("cosmos.nardeai.student.dataset.maxTurns")?.toIntOrNull() ?: 700
        val sampleEvery = System.getProperty("cosmos.nardeai.student.dataset.sampleEvery")?.toIntOrNull() ?: 2

        val report = TeacherDatasetExporter.generateCsv(
            requestedPositions = requested,
            seed = seed,
            maxGames = maxGames,
            maxTurnsPerGame = maxTurns,
            sampleEveryTurns = sampleEvery,
            teacherPlies = 2,
            mixedDifficulty = true,
            includeTemporaryTeacherLabels = false
        )

        val directory = File("build/nardeai-student-dataset")
        directory.mkdirs()
        val csvFile = File(directory, "nardeai-student-positions.csv")
        csvFile.writeText(report.csv, Charsets.UTF_8)

        val summary = buildString {
            appendLine("COSMOS 64/128 NARDEAI STUDENT POSITIONS")
            appendLine("requestedPositions=$requested")
            appendLine("exportedRows=" + report.rows)
            appendLine("completedGames=" + report.completedGames)
            appendLine("unfinishedGames=" + report.unfinishedGames)
            appendLine("openingRows=" + report.openingRows)
            appendLine("middleRows=" + report.middleRows)
            appendLine("endgameRows=" + report.endgameRows)
            appendLine("seed=$seed")
            appendLine("positionSource=balanced Cosmos Bot 3-5 mix")
            appendLine("difficultyMix=" + report.difficultyMix)
            appendLine("labels=temporary Cosmos search values; replace with NardeAI search teacher")
            appendLine("splitKey=game_id")
            appendLine("csvBytes=" + csvFile.length())
        }
        File(directory, "nardeai-student-dataset-report.txt").writeText(summary, Charsets.UTF_8)
        println(summary)

        assertTrue("CSV must contain at least one row", report.rows > 0)
        assertTrue("CSV must contain all 194 feature columns", report.csv.startsWith(
            (0 until NeuralPositionEvaluator.INPUTS).joinToString(",") { "feature_$it" }
        ))
        assertTrue("CSV file must be written", csvFile.isFile && csvFile.length() > 0)
    }
}
