package ru.cosmosa27.backgammon

import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

/**
 * Optional preflight for the exact V2 checkpoint downloaded by android.yml.
 * It deliberately does not install this experimental checkpoint as Orion128.
 */
class NeuralValueNetworkV2ArtifactTest {

    @Test
    fun pinnedV2ArtifactLoadsAndProducesFiniteProbability() {
        val snapshotPath = System.getProperty("cosmos.neural128.snapshot")
        assumeTrue(
            "No V2 artifact path supplied; artifact preflight is only enabled by android.yml.",
            !snapshotPath.isNullOrBlank()
        )

        val snapshotFile = File(requireNotNull(snapshotPath))
        require(snapshotFile.isFile && snapshotFile.length() > 0L) {
            "V2 model snapshot is missing or empty: ${snapshotFile.absolutePath}"
        }

        val snapshot = snapshotFile.readText(Charsets.UTF_8)
        require(snapshot.lineSequence().firstOrNull() == "COSMOS_NARDE_MLP_V2") {
            "V2 checkpoint has an unexpected format header"
        }
        require(snapshot.lineSequence().drop(1).firstOrNull() == "194,128,128,1") {
            "V2 checkpoint architecture must be 194,128,128,1"
        }

        val model = NeuralValueNetworkV2.deserialize(snapshot)
        val probability = model.probability(Position.initial(), Side.WHITE)
        assertTrue(
            "V2 checkpoint must produce a finite probability in [0,1], got $probability",
            probability.isFinite() && probability in 0.0..1.0
        )
    }
}
