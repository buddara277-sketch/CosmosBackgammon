package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

class Neural128BaselineEvaluationTest {
    @Test
    fun compare128AgainstFrozen64OnIndependentHeldOutPositionsWhenRequested() {
        val positions = (
            System.getenv("COSMOS_NEURAL128_EVAL_POSITIONS")
                ?: System.getProperty("cosmos.neural128.evaluation.positions")
                ?: "0"
            ).toIntOrNull() ?: 0
        assumeTrue("Set COSMOS_NEURAL128_EVAL_POSITIONS=400 to run held-out evaluation", positions > 0)

        val seed = (
            System.getenv("COSMOS_NEURAL128_EVAL_SEED")
                ?: System.getProperty("cosmos.neural128.evaluation.seed")
                ?: "20261209"
            ).toInt()
        val maxTurns = (
            System.getenv("COSMOS_NEURAL128_EVAL_MAX_TURNS")
                ?: System.getProperty("cosmos.neural128.evaluation.maxTurns")
                ?: "700"
            ).toInt()

        val directory = File("build/neural-training-128")
        val control = File(directory, "control/cosmos-narde-mlp.txt")
        val model128 = File(directory, "cosmos-narde-mlp-v2.txt")
        assertTrue("Frozen 64x64 control model is missing", control.isFile)
        assertTrue("Trained 128x128 model is missing", model128.isFile)

        val report = Neural128BaselineEvaluation.evaluate(
            neural64Snapshot = control.readText(),
            neural128Snapshot = model128.readText(),
            positions = positions,
            seed = seed,
            maxTurns = maxTurns
        )
        val output = report.asText()
        val reportFile = File(directory, "neural-128-vs-64-validation-report.txt")
        reportFile.writeText(output)
        println(output)
        assertTrue("Validation sample must contain at least 30 positions", report.positions >= 30)
        assertTrue("Brier scores must be finite", report.brier64.isFinite() && report.brier128.isFinite())
        assertTrue("Evaluation report must be saved", reportFile.isFile && reportFile.length() > 0)
    }
}
