package ru.cosmosa27.backgammon

/** Deterministic contract checks for portable Mega Teacher inference and feature parity. */
fun main() {
    val digestA = "a".repeat(64)
    val digestB = "b".repeat(64)
    val digestC = "c".repeat(64)
    val firstWeights = buildList {
        add((0 until 282).joinToString(",") { index -> if (index == 0) "1" else "0" })
        add((0 until 282).joinToString(",") { index -> if (index == 36) "1" else "0" })
    }
    val snapshot = buildString {
        appendLine("COSMOS_MEGA_TEACHER_MLP_V1")
        appendLine("FEATURE_SCHEMA=cosmos-mega-teacher-state-action/v1")
        appendLine("FEATURE_COUNT=282")
        appendLine("PLAN_ID=$digestA")
        appendLine("TRAINING_DATA_SHA256=$digestB")
        appendLine("CHECKPOINT_SHA256=$digestC")
        appendLine("LAYER_COUNT=2")
        appendLine("LAYER=282,2")
        firstWeights.forEach { appendLine("W=$it") }
        appendLine("B=0,0")
        appendLine("LAYER=2,1")
        appendLine("W=2,-1")
        appendLine("B=0.25")
    }
    val ranker = MegaTeacherActionRanker.deserialize(snapshot)
    check(ranker.planId == digestA)
    check(ranker.trainingDataSha256 == digestB)
    check(ranker.checkpointSha256 == digestC)

    val position = Position.initial()
    val whitePath = Rules.legalMovePaths(position, Side.WHITE, listOf(1, 2), 0).first()
    val whiteFeatures = MegaTeacherFeatureEncoder.encodeCandidate(
        position, Side.WHITE, listOf(1, 2), 0, false, whitePath
    )
    check(whiteFeatures.size == 282)
    check(whiteFeatures[0] == 1f)
    check(whiteFeatures[36] == 1f)
    check(kotlin.math.abs(ranker.score(whiteFeatures) - 1.25) < 1e-6)

    val blackPath = Rules.legalMovePaths(position, Side.BLACK, listOf(1, 2), 0).first()
    val blackFeatures = MegaTeacherFeatureEncoder.encodeCandidate(
        position, Side.BLACK, listOf(1, 2), 0, false, blackPath
    )
    check(blackFeatures[0] == 1f)
    check(blackFeatures[36] == 1f)

    val bearingOffFeatures = MegaTeacherFeatureEncoder.encodeCandidate(
        Position(List(24) { index -> if (index == 23) 1 else 0 }, whiteOff = 14),
        Side.WHITE, listOf(1, 2), 0, false, listOf(Move(23, -1, 1))
    )
    check(bearingOffFeatures[58 + 24 + 24] == 1f)
    check(bearingOffFeatures[58 + 49] == 1f)
    check(bearingOffFeatures[58 + 55] == 1f)

    val legalFirstMoves = Rules.legalMoves(position, Side.WHITE, listOf(1, 2), 0)
    val alice = object : PositionValueEvaluator {
        override fun value(position: Position, sideToMove: Side): Double =
            position.points.mapIndexed { index, count -> (index + 1) * count }.sum() *
                sideToMove.sign / 1000.0
    }
    val aliceOnly = NeuralExpectiminimax.chooseMove(
        position, Side.WHITE, listOf(1, 2), 0, false, legalFirstMoves, alice, depth = 1
    )
    val zeroWeight = NeuralExpectiminimax.chooseMoveWithTeacher(
        position, Side.WHITE, listOf(1, 2), 0, false, legalFirstMoves,
        alice, ranker, teacherWeight = 0.0, depth = 1
    )
    check(aliceOnly == zeroWeight)
    val assisted = NeuralExpectiminimax.chooseMoveWithTeacher(
        position, Side.WHITE, listOf(1, 2), 0, false, legalFirstMoves,
        alice, ranker, teacherWeight = 0.10, depth = 1
    )
    check(assisted in legalFirstMoves)
    println("MEGA_TEACHER_RANKER_CONTRACT_PASS: parser, 282-feature parity, both sides, bear-off, scalar inference, Alice ablation and legal reranking")
}
