package ru.cosmosa27.backgammon

/** Deterministic contract checks for portable Mega Teacher inference and feature parity. */
fun main() {
    val digestA = "a".repeat(64)
    val digestB = "b".repeat(64)
    val digestC = "c".repeat(64)
    val firstWeights = buildList {
        add((0 until 294).joinToString(",") { index -> if (index == 0) "1" else "0" })
        add((0 until 294).joinToString(",") { index -> if (index == 36) "1" else "0" })
    }
    val snapshot = buildString {
        appendLine("COSMOS_MEGA_TEACHER_MLP_V1")
        appendLine("FEATURE_SCHEMA=cosmos-mega-teacher-state-action/v2")
        appendLine("FEATURE_COUNT=294")
        appendLine("PLAN_ID=$digestA")
        appendLine("TRAINING_DATA_SHA256=$digestB")
        appendLine("CHECKPOINT_SHA256=$digestC")
        appendLine("LAYER_COUNT=2")
        appendLine("LAYER=294,2")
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

    // 100 deterministic random boards: rotate by 12 and swap colors/sides.
    val random = kotlin.random.Random(20261210)
    repeat(100) { sample ->
        val shuffled = (0 until 24).shuffled(random)
        val whitePoints = shuffled.take(12)
        val blackPoints = shuffled.drop(12)
        val board = MutableList(24) { 0 }
        repeat(15) {
            board[whitePoints.random(random)]++
            board[blackPoints.random(random)]--
        }
        val rotated = List(24) { index -> -board[(index + 12) % 24] }
        val fromWhite = whitePoints.first()
        val toWhite = (fromWhite + 1) % 24
        val whiteVector = MegaTeacherFeatureEncoder.encodeCandidate(
            Position(board, 0, 0), Side.WHITE, listOf(1, 2), 0, false,
            listOf(Move(fromWhite, toWhite, 1))
        )
        val blackVector = MegaTeacherFeatureEncoder.encodeCandidate(
            Position(rotated, 0, 0), Side.BLACK, listOf(1, 2), 0, false,
            listOf(Move((fromWhite + 12) % 24, (toWhite + 12) % 24, 1))
        )
        check(whiteVector.contentEquals(blackVector)) {
            "v2 mirror symmetry mismatch in randomized sample $sample"
        }
        val shared = StrategicPositionFeatures.encode(
            Position(board, 0, 0), Side.WHITE, listOf(Move(fromWhite, toWhite, 1))
        )
        check(whiteVector.copyOfRange(58, 70).contentEquals(shared)) {
            "encoder and search strategic features diverged in sample $sample"
        }
        check(kotlin.math.abs(
            StrategicPositionFeatures.evaluation(Position(board, 0, 0), Side.WHITE) -
                StrategicPositionFeatures.evaluation(Position(rotated, 0, 0), Side.BLACK)
        ) < 1e-6) {
            "side-relative strategic evaluator changed under color rotation in sample $sample"
        }
    }

    val position = Position.initial()
    val whitePath = Rules.legalMovePaths(position, Side.WHITE, listOf(1, 2), 0).first()
    val whiteFeatures = MegaTeacherFeatureEncoder.encodeCandidate(
        position, Side.WHITE, listOf(1, 2), 0, false, whitePath
    )
    check(whiteFeatures.size == 294)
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
    check(bearingOffFeatures[70 + 24 + 24] == 1f)
    check(bearingOffFeatures[70 + 49] == 1f)
    check(bearingOffFeatures[70 + 55] == 1f)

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
    println("MEGA_TEACHER_RANKER_CONTRACT_PASS: parser, 294-feature parity, both sides, bear-off, scalar inference, Alice ablation and legal reranking")
}
