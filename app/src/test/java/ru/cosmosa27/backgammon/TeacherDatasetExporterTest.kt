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
    @Test
    fun exportMegaTeacherGameLogWhenRequested() {
        val requested = System.getProperty("cosmos.mega.teacher.dataset.positions")?.toIntOrNull() ?: 0
        assumeTrue("Set -Dcosmos.mega.teacher.dataset.positions=1200 to export the Mega Teacher game log", requested > 0)

        val seed = System.getProperty("cosmos.mega.teacher.dataset.seed")?.toIntOrNull() ?: 20261222
        val maxGames = System.getProperty("cosmos.mega.teacher.dataset.maxGames")?.toIntOrNull() ?: 200
        val maxTurns = System.getProperty("cosmos.mega.teacher.dataset.maxTurns")?.toIntOrNull() ?: 700
        val sampleEvery = System.getProperty("cosmos.mega.teacher.dataset.sampleEvery")?.toIntOrNull() ?: 1
        val maxSamplesPerPhase = System.getProperty("cosmos.mega.teacher.dataset.maxSamplesPerPhase")?.toIntOrNull() ?: 700
        val mixedDifficulty = System.getProperty("cosmos.mega.teacher.dataset.mixedDifficulty")?.toBooleanStrictOrNull() ?: true
        val sourceReference = System.getProperty("cosmos.mega.teacher.dataset.sourceReference") ?: "experiment/cosmos-mega-teacher-foundation"
        val engineVersion = System.getProperty("cosmos.mega.teacher.dataset.engineVersion") ?: "cosmos-rules-v1"
        val sourceCommit = System.getProperty("cosmos.mega.teacher.dataset.sourceCommit")
            ?: error("Exact source commit is required for Mega Teacher dataset provenance")

        val report = TeacherDatasetExporter.generateJsonl(
            requestedPositions = requested,
            seed = seed,
            sourceReference = sourceReference,
            engineVersion = engineVersion,
            sourceCommit = sourceCommit,
            maxGames = maxGames,
            maxTurnsPerGame = maxTurns,
            sampleEveryTurns = sampleEvery,
            maxSamplesPerPhasePerGame = maxSamplesPerPhase,
            mixedDifficulty = mixedDifficulty
        )

        val directory = File("build/mega-teacher-dataset")
        directory.mkdirs()
        val jsonlFile = File(directory, "game-log.jsonl")
        TeacherDatasetExporter.writeJsonl(jsonlFile, report)
        val summary = buildString {
            appendLine("COSMOS MEGA TEACHER GAME LOG")
            appendLine("requestedPositions=$requested")
            appendLine("exportedPositions=${report.positions}")
            appendLine("completedGames=${report.completedGames}")
            appendLine("unfinishedGames=${report.unfinishedGames}")
            appendLine("seed=$seed")
            appendLine("mixedDifficulty=$mixedDifficulty")
            appendLine("sourceReference=$sourceReference")
            appendLine("engineVersion=$engineVersion")
            appendLine("sourceCommit=$sourceCommit")
            appendLine("jsonlBytes=${jsonlFile.length()}")
            appendLine("format=cosmos-mega-teacher-jsonl/v1")
            appendLine("candidatePaths=complete Rules.legalMovePaths")
        }
        File(directory, "game-log-report.txt").writeText(summary, Charsets.UTF_8)
        println(summary)

        assertTrue("At least one completed game and one analysis position must be exported",
            report.completedGames > 0 && report.positions > 0)
        assertTrue("Canonical JSONL file must be written", jsonlFile.isFile && jsonlFile.length() > 0)
        assertTrue("Each exported record must include the canonical schema",
            jsonlFile.readLines().all { it.contains("cosmos-mega-teacher-jsonl") })
        assertTrue("Each exported record must contain legal candidate paths",
            jsonlFile.readLines().all { it.contains("candidates") })
    }

}
