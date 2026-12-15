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

    // Known-answer strategic fixtures: a one-move prime extension is allowed only
    // when the destination is empty for both sides and remains on the board.
    val primeBoard = MutableList(24) { 0 }
    primeBoard[0] = 2
    for (point in 2..6) primeBoard[point] = 2
    val openPrimePotential = StrategicPositionFeatures.encode(Position(primeBoard), Side.WHITE)[6]
    val blockedPrimeBoard = primeBoard.toMutableList().also {
        it[1] = -1
        it[7] = -1
    }
    val blockedPrimePotential =
        StrategicPositionFeatures.encode(Position(blockedPrimeBoard), Side.WHITE)[6]
    check(openPrimePotential > blockedPrimePotential) {
        "prime potential must reject opponent-occupied destinations"
    }

    val initialStrategic = StrategicPositionFeatures.encode(Position.initial(), Side.WHITE)
    check(kotlin.math.abs(initialStrategic[8] - 1f / 6f) < 1e-6) {
        "opponent entry into the white home must use opponent-relative coordinates"
    }
    check(kotlin.math.abs(initialStrategic[9] - 1f / 6f) < 1e-6) {
        "white entry into the black home must use white-relative coordinates"
    }

    // An entering-side checker already occupying an opponent-home point is not
    // an open destination. This must match feature_encoding.py's empty-for-both rule.
    val occupiedHomeBoard = MutableList(24) { 0 }
    occupiedHomeBoard[0] = 1
    occupiedHomeBoard[12] = -1
    occupiedHomeBoard[18] = -1
    val occupiedHomePosition = Position(occupiedHomeBoard, whiteOff = 14, blackOff = 13)
    val occupiedHomeFeatures =
        StrategicPositionFeatures.encode(occupiedHomePosition, Side.WHITE)
    check(kotlin.math.abs(occupiedHomeFeatures[8] - 5f / 6f) < 1e-6) {
        "an occupied home destination must not be counted as an open entry"
    }

    // A legal six-point blockade must identify checkers behind it for both sides.
    // White has passed the block at point 12; black's six-point prime is at 6..11.
    val blockadeBoard = MutableList(24) { 0 }
    for (point in 0..5) blockadeBoard[point] = 2
    blockadeBoard[12] = 3
    for (point in 6..11) blockadeBoard[point] = -2
    blockadeBoard[18] = -3
    val blockadePosition = Position(blockadeBoard)
    check(blockadePosition.checkers(Side.WHITE) == 15 && blockadePosition.checkers(Side.BLACK) == 15)
    check(Rules.legalMovePaths(blockadePosition, Side.WHITE, listOf(1, 2), 0).isNotEmpty())
    check(Rules.legalMovePaths(blockadePosition, Side.BLACK, listOf(1, 2), 0).isNotEmpty())
    val blockadeFeatures = StrategicPositionFeatures.encode(blockadePosition, Side.WHITE)
    check(blockadeFeatures[10] > 0f) {
        "white checkers behind a legal black six-point blockade must be detected"
    }
    check(blockadeFeatures[11] > 0f) {
        "black checkers behind a legal white six-point blockade must be detected"
    }
    val mirroredBlockade = List(24) { index -> -blockadeBoard[(index + 12) % 24] }
    val mirroredFeatures = StrategicPositionFeatures.encode(Position(mirroredBlockade), Side.BLACK)
    check(blockadeFeatures.contentEquals(mirroredFeatures)) {
        "blockade and trapped-checker features must be invariant under color rotation"
    }

    // A seven-point enemy run contains two overlapping six-point windows,
    // but a trapped checker must be counted only once.
    val sevenPointBlock = MutableList(24) { 0 }
    sevenPointBlock[0] = 1
    sevenPointBlock[13] = 2 // white has passed both six-point windows
    for (point in 6..12) sevenPointBlock[point] = -1
    // Complete both armies with borne-off checkers: this is a full 15-v-15 fixture.
    val sevenPointPosition = Position(sevenPointBlock, whiteOff = 12, blackOff = 8)
    check(sevenPointPosition.checkers(Side.WHITE) == 15 && sevenPointPosition.checkers(Side.BLACK) == 15)
    check(Rules.legalMovePaths(sevenPointPosition, Side.WHITE, listOf(1, 2), 0).isNotEmpty())
    check(Rules.legalMovePaths(sevenPointPosition, Side.BLACK, listOf(1, 2), 0).isNotEmpty())
    val sevenPointFeatures =
        StrategicPositionFeatures.encode(sevenPointPosition, Side.WHITE)
    check(kotlin.math.abs(sevenPointFeatures[10] - 1f / 15f) < 1e-6) {
        "one checker behind a seven-point prime must count once, not once per overlapping window"
    }

    // Removing one point from the seven-point run opens the blockade and releases
    // the checker from the trapped-checker feature.
    val brokenSevenPointBlock = sevenPointBlock.toMutableList().also {
        it[9] = 0
        it[5] = -1 // relocate the checker; preserve the full 15-checker army
    }
    val releasedPosition = Position(brokenSevenPointBlock, whiteOff = 12, blackOff = 8)
    check(releasedPosition.checkers(Side.WHITE) == 15 && releasedPosition.checkers(Side.BLACK) == 15)
    check(Rules.legalMovePaths(releasedPosition, Side.WHITE, listOf(1, 2), 0).isNotEmpty())
    check(Rules.legalMovePaths(releasedPosition, Side.BLACK, listOf(1, 2), 0).isNotEmpty())
    val releasedFeatures =
        StrategicPositionFeatures.encode(releasedPosition, Side.WHITE)
    check(releasedFeatures[10] == 0f) {
        "a broken six-point blockade must not count the checker as trapped"
    }

    check(
        StrategicPositionFeatures.evaluation(releasedPosition, Side.WHITE) >
            StrategicPositionFeatures.evaluation(sevenPointPosition, Side.WHITE)
    ) {
        "breaking the opponent blockade must improve the trapped side's strategic evaluation"
    }

    // Ablation: quantify the exact incremental contribution of the v2 layer
    // on complete legal blockade/release positions without changing the baseline.
    val baselineBlocked = ExpertSearch.evaluateForAblation(sevenPointPosition, Side.WHITE, false)
    val fullBlocked = ExpertSearch.evaluateForAblation(sevenPointPosition, Side.WHITE, true)
    val baselineReleased = ExpertSearch.evaluateForAblation(releasedPosition, Side.WHITE, false)
    val fullReleased = ExpertSearch.evaluateForAblation(releasedPosition, Side.WHITE, true)
    check(kotlin.math.abs(
        (fullBlocked - baselineBlocked) -
            StrategicPositionFeatures.evaluation(sevenPointPosition, Side.WHITE) * 8.0
    ) < 1e-6)
    check(kotlin.math.abs(
        (fullReleased - baselineReleased) -
            StrategicPositionFeatures.evaluation(releasedPosition, Side.WHITE) * 8.0
    ) < 1e-6)
    println("EVALUATOR_ABLATION: blocked baseline=$baselineBlocked full=$fullBlocked; released baseline=$baselineReleased full=$fullReleased")
    // Print every v2 term separately to detect duplicated or dominant signals.
    fun printStrategicBreakdown(label: String, position: Position, side: Side) {
        val f = StrategicPositionFeatures.encode(position, side)
        val contribution = doubleArrayOf(
            f[0] * 1.8, -f[2] * 1.35, f[4] * 3.2, f[6] * 2.2,
            -f[8] * 2.0, -f[10] * 3.0,
            -f[1] * 1.8, f[3] * 1.35, -f[5] * 3.2, -f[7] * 2.2,
            f[9] * 2.0, f[11] * 3.0
        ).map { it * 8.0 }
        println(
            "STRATEGIC_BREAKDOWN " + label + " features=" +
                f.joinToString(",") { String.format(java.util.Locale.US, "%.4f", it) } +
                " contributions=" +
                contribution.joinToString(",") { String.format(java.util.Locale.US, "%.4f", it) } +
                " total=" + String.format(java.util.Locale.US, "%.4f", contribution.sum())
        )
    }
    printStrategicBreakdown("blocked", sevenPointPosition, Side.WHITE)
    printStrategicBreakdown("released", releasedPosition, Side.WHITE)

    // Tactical root ranking: compare legacy and v2-augmented scores over
    // exactly the same production-legal full-turn candidates.
    fun moveKey(path: List<Move>): String =
        path.joinToString(";") { "${it.from},${it.to},${it.die}" }
    fun verifyAblationRanking(label: String, position: Position, side: Side, dice: List<Int>) {
        val legal = Rules.legalMovePaths(position, side, dice, 0)
            .filter { it.isNotEmpty() }
        val candidates = ExpertSearch.rankCandidatesForAblation(position, side, dice, 0, false)
        check(candidates.isNotEmpty()) { "$label must expose legal full-turn candidates" }
        check(candidates.all { it.path in legal }) { "$label ranking included a non-legal path" }
        check(candidates.all {
            kotlin.math.abs(it.fullScore - it.baselineScore - it.strategicDelta) < 1e-6 &&
                it.baselineScore.isFinite() && it.fullScore.isFinite()
        }) { "$label ablation scores must be finite and additive" }
        val baselineOrder = candidates.sortedByDescending { it.baselineScore }
        val fullOrder = candidates.sortedByDescending { it.fullScore }
        val baselineTop = moveKey(baselineOrder.first().path)
        val fullTop = moveKey(fullOrder.first().path)
        var inversions = 0
        for (i in candidates.indices) for (j in i + 1 until candidates.size) {
            val a = candidates[i]
            val b = candidates[j]
            if ((a.baselineScore - b.baselineScore) * (a.fullScore - b.fullScore) < 0.0) inversions++
        }
        fun describe(candidate: ExpertAblationCandidate): String =
            moveKey(candidate.path) + "|base=" + String.format(java.util.Locale.US, "%.4f", candidate.baselineScore) +
                "|delta=" + String.format(java.util.Locale.US, "%.4f", candidate.strategicDelta) +
                "|full=" + String.format(java.util.Locale.US, "%.4f", candidate.fullScore)
        val baselineLeaders = baselineOrder.take(5).joinToString(" || ") { describe(it) }
        val fullLeaders = fullOrder.take(5).joinToString(" || ") { describe(it) }
        println("TACTICAL_ABLATION $label side=$side candidates=${candidates.size} rank_inversions=$inversions baseline_top=$baselineTop full_top=$fullTop")
        println("TACTICAL_BASELINE_TOP5 $label $baselineLeaders")
        println("TACTICAL_FULL_TOP5 $label $fullLeaders")
        // Mirror the same position and swap colors. The ranking score for every
        // corresponding legal sequence must remain invariant.
        val mirrored = Position(
            List(24) { index -> -position.points[(index + 12) % 24] },
            whiteOff = position.blackOff,
            blackOff = position.whiteOff
        )
        val mirrorCandidates = ExpertSearch.rankCandidatesForAblation(
            mirrored, side.opponent(), dice, 0, false
        ).associateBy { moveKey(it.path) }
        for (candidate in candidates) {
            val mirroredPath = candidate.path.map { move ->
                Move((move.from + 12) % 24, if (move.to == -1) -1 else (move.to + 12) % 24, move.die)
            }
            val counterpart = mirrorCandidates[moveKey(mirroredPath)]
                ?: error("$label mirror is missing a legal corresponding path")
            check(kotlin.math.abs(candidate.baselineScore - counterpart.baselineScore) < 1e-6)
            check(kotlin.math.abs(candidate.fullScore - counterpart.fullScore) < 1e-6)
        }
    }

    // Correlate the strategic layer with the legacy evaluator's explicit
    // prime-related terms across every legal blockade candidate. Also isolate
    // candidates that participate in no pairwise rank inversion.
    fun List<Double>.averageOrZero(): Double = if (isEmpty()) 0.0 else average()
    fun pearson(xs: List<Double>, ys: List<Double>): Double {
        val mx = xs.average()
        val my = ys.average()
        val numerator = xs.indices.sumOf { (xs[it] - mx) * (ys[it] - my) }
        val dx = xs.sumOf { (it - mx) * (it - mx) }
        val dy = ys.sumOf { (it - my) * (it - my) }
        return if (dx <= 1e-12 || dy <= 1e-12) 0.0 else numerator / kotlin.math.sqrt(dx * dy)
    }
    fun ranks(values: List<Double>): List<Double> {
        val order = values.indices.sortedBy { values[it] }
        val result = MutableList(values.size) { 0.0 }
        var start = 0
        while (start < order.size) {
            var end = start + 1
            while (end < order.size && values[order[end]] == values[order[start]]) end++
            val averageRank = (start + 1 + end).toDouble() / 2.0
            for (index in start until end) result[order[index]] = averageRank
            start = end
        }
        return result
    }
    fun diagnosePrimeOverlap(position: Position, side: Side, dice: List<Int>) {
        val candidates = ExpertSearch.rankCandidatesForAblation(position, side, dice, 0, false)
        val rootPrime = ExpertSearch.baselinePrimeContribution(position, side)
        val rootLayer = StrategicPositionFeatures.evaluation(position, side) * 8.0
        val primeDeltas = candidates.map { candidate ->
            var after = position
            for (move in candidate.path) after = Rules.apply(after, side, move)
            ExpertSearch.baselinePrimeContribution(after, side) - rootPrime
        }
        // rankCandidatesForAblation exposes the absolute strategic score of
        // each resulting board. Subtract the root score to measure each move's
        // actual incremental effect rather than a large shared position offset.
        val layerDeltas = candidates.map { it.strategicDelta - rootLayer }
        fun componentVector(board: Position): DoubleArray {
            val f = StrategicPositionFeatures.encode(board, side)
            return doubleArrayOf(
                f[0] * 1.8, -f[1] * 1.8,
                -f[2] * 1.35, f[3] * 1.35,
                f[4] * 3.2, -f[5] * 3.2,
                f[6] * 2.2, -f[7] * 2.2,
                -f[8] * 2.0, f[9] * 2.0,
                -f[10] * 3.0, f[11] * 3.0
            ).also { values -> for (i in values.indices) values[i] *= 8.0 }
        }
        val rootComponents = componentVector(position)
        val componentDeltas = candidates.map { candidate ->
            var after = position
            for (move in candidate.path) after = Rules.apply(after, side, move)
            val afterComponents = componentVector(after)
            DoubleArray(5) { group ->
                val indices = when (group) {
                    0 -> 0..1       // occupied-point density
                    1 -> 2..3       // excess stacks
                    2 -> 4..7       // longest prime and prime potential
                    3 -> 8..9       // home-entry access
                    else -> 10..11 // trapped checkers
                }
                indices.sumOf { afterComponents[it] - rootComponents[it] }
            }
        }
        val rootLegacyLongest = ExpertSearch.baselineLongestPrimeContribution(position, side)
        val rootLegacyTrapped = ExpertSearch.baselineTrappedContribution(position, side)
        val legacyLongestDeltas = candidates.map { candidate ->
            var after = position
            for (move in candidate.path) after = Rules.apply(after, side, move)
            ExpertSearch.baselineLongestPrimeContribution(after, side) - rootLegacyLongest
        }
        val legacyTrappedDeltas = candidates.map { candidate ->
            var after = position
            for (move in candidate.path) after = Rules.apply(after, side, move)
            ExpertSearch.baselineTrappedContribution(after, side) - rootLegacyTrapped
        }
        val strategicPrimeDeltas = componentDeltas.map { it[2] }
        val strategicTrappedDeltas = componentDeltas.map { it[4] }
        fun standardDeviation(values: List<Double>): Double {
            if (values.isEmpty()) return 0.0
            val mean = values.average()
            return kotlin.math.sqrt(values.sumOf { (it - mean) * (it - mean) } / values.size)
        }
        val baseOrder = candidates.indices.sortedByDescending { candidates[it].baselineScore }
        val fullOrder = candidates.indices.sortedByDescending { candidates[it].fullScore }
        val baseRanks = baseOrder.withIndex().associate { it.value to it.index }
        val fullRanks = fullOrder.withIndex().associate { it.value to it.index }
        val involved = mutableSetOf<Int>()
        for (i in candidates.indices) for (j in i + 1 until candidates.size) {
            if ((candidates[i].baselineScore - candidates[j].baselineScore) *
                (candidates[i].fullScore - candidates[j].fullScore) < 0.0) {
                involved.add(i)
                involved.add(j)
            }
        }
        val unaffected = candidates.indices.filter { it !in involved }
        val noInversionAbs = unaffected.map { kotlin.math.abs(layerDeltas[it]) }
        println(
            "PRIME_OVERLAP blockade candidates=${candidates.size} inversion_pairs=${candidates.indices.sumOf { i ->
                (i + 1 until candidates.size).count { j ->
                    (candidates[i].baselineScore - candidates[j].baselineScore) *
                        (candidates[i].fullScore - candidates[j].fullScore) < 0.0
                }
            }} involved_candidates=${involved.size} pearson=${String.format(java.util.Locale.US, "%.4f", pearson(primeDeltas, layerDeltas))}" +
                " spearman=${String.format(java.util.Locale.US, "%.4f", pearson(ranks(primeDeltas), ranks(layerDeltas)))}" +
                " layer_std=${String.format(java.util.Locale.US, "%.4f", standardDeviation(layerDeltas))}" +
                " layer_range=${String.format(java.util.Locale.US, "%.4f", (layerDeltas.maxOrNull() ?: 0.0) - (layerDeltas.minOrNull() ?: 0.0))}" +
                " no_inversion_candidates=${unaffected.size} no_inversion_layer_std=${String.format(java.util.Locale.US, "%.4f", standardDeviation(unaffected.map { layerDeltas[it] }))}" +
                " no_inversion_layer_range=${String.format(java.util.Locale.US, "%.4f", (unaffected.maxOfOrNull { layerDeltas[it] } ?: 0.0) - (unaffected.minOfOrNull { layerDeltas[it] } ?: 0.0))}"
        )
        println(
            "COMPONENT_OVERLAP blockade" +
                " prime_pearson=${String.format(java.util.Locale.US, "%.4f", pearson(legacyLongestDeltas, strategicPrimeDeltas))}" +
                " prime_spearman=${String.format(java.util.Locale.US, "%.4f", pearson(ranks(legacyLongestDeltas), ranks(strategicPrimeDeltas)))}" +
                " trapped_pearson=${String.format(java.util.Locale.US, "%.4f", pearson(legacyTrappedDeltas, strategicTrappedDeltas))}" +
                " trapped_spearman=${String.format(java.util.Locale.US, "%.4f", pearson(ranks(legacyTrappedDeltas), ranks(strategicTrappedDeltas)))}" +
                " candidates=${candidates.size}"
        )
        val componentNames = listOf("occupancy", "stacks", "prime", "home", "trapped")
        candidates.forEachIndexed { index, candidate ->
            println(
                "PRIME_OVERLAP_CANDIDATE index=$index inverted=${index in involved}" +
                    " prime_move_delta=${String.format(java.util.Locale.US, "%.4f", primeDeltas[index])}" +
                    " layer_move_delta=${String.format(java.util.Locale.US, "%.4f", layerDeltas[index])}" +
                    " components=" + componentNames.indices.joinToString(",") { group ->
                        "${componentNames[group]}:${String.format(java.util.Locale.US, "%.4f", componentDeltas[index][group])}"
                    } +
                    " baseRank=${baseRanks[index]} fullRank=${fullRanks[index]}"
            )
        }
    }
    diagnosePrimeOverlap(blockadePosition, Side.WHITE, listOf(1, 2))

    verifyAblationRanking("opening", Position.initial(), Side.WHITE, listOf(1, 2))
    verifyAblationRanking("blockade", blockadePosition, Side.WHITE, listOf(1, 2))
    val bearOffBoard = MutableList(24) { 0 }
    bearOffBoard[18] = 1
    bearOffBoard[20] = 2
    bearOffBoard[23] = 2
    bearOffBoard[6] = -1
    bearOffBoard[8] = -2
    bearOffBoard[11] = -2
    val bearOffPosition = Position(bearOffBoard, whiteOff = 10, blackOff = 10)
    check(bearOffPosition.checkers(Side.WHITE) == 15 && bearOffPosition.checkers(Side.BLACK) == 15)
    verifyAblationRanking("bear-off", bearOffPosition, Side.WHITE, listOf(1, 6))

    // The evaluator must reward a real six-point prime for the side that owns it.
    val noPrimeBoard = MutableList(24) { 0 }
    noPrimeBoard[0] = 15
    noPrimeBoard[12] = -15
    val madePrimeBoard = noPrimeBoard.toMutableList()
    madePrimeBoard[0] = 9
    for (point in 1..6) madePrimeBoard[point] = 1
    val noPrimeScore = StrategicPositionFeatures.evaluation(Position(noPrimeBoard), Side.WHITE)
    val madePrimeScore = StrategicPositionFeatures.evaluation(Position(madePrimeBoard), Side.WHITE)
    check(madePrimeScore > noPrimeScore) {
        "own six-point prime must improve the side-relative strategic score"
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

    // Four-checker stack acceptance fixture: compare splitting a stack against
    // advancing an isolated runner with the same dice and full-turn length.
    // Black moves upward from point 12; head is intentionally not a candidate.
    val stackBoard = MutableList(24) { 0 }
    stackBoard[0] = 15
    stackBoard[12] = -9
    stackBoard[13] = -4
    stackBoard[16] = -1
    stackBoard[20] = -1
    val stackPosition = Position(stackBoard)
    check(stackPosition.checkers(Side.WHITE) == 15 && stackPosition.checkers(Side.BLACK) == 15)
    val stackLegal = Rules.legalMovePaths(stackPosition, Side.BLACK, listOf(1, 2), 1)
    check(stackLegal.any { path -> path.any { it.from == 13 } }) {
        "four-checker stack fixture must permit a legal stack-splitting move"
    }
    check(stackLegal.any { path -> path.firstOrNull()?.from == 20 }) {
        "four-checker stack fixture must permit the runner alternative"
    }
    val stackCandidates = ExpertSearch.rankCandidatesForAblation(
        stackPosition, Side.BLACK, listOf(1, 2), 1, false
    )
    fun hasStackSplit(path: List<Move>) = path.any { it.from == 13 && it.to == 14 }
    fun hasRunnerAdvance(path: List<Move>) = path.any { it.from == 20 && it.to == 21 }
    val splitCandidate = stackCandidates.firstOrNull { hasStackSplit(it.path) }
        ?: error("stack-splitting candidate missing from legal ranking")
    val runnerCandidate = stackCandidates.firstOrNull { hasRunnerAdvance(it.path) }
        ?: error("runner candidate missing from legal ranking")
    val splitFeatures = StrategicPositionFeatures.encode(
        stackPosition, Side.BLACK, splitCandidate.path
    )
    val runnerFeatures = StrategicPositionFeatures.encode(
        stackPosition, Side.BLACK, runnerCandidate.path
    )
    check(splitFeatures[2] <= runnerFeatures[2]) {
        "splitting a four-checker stack must not increase own excess-stack feature"
    }
    println(
        "FOUR_CHECKER_STACK legal_paths=${stackLegal.size} distinct_candidates=${stackCandidates.size}" +
            " split=" + moveKey(splitCandidate.path) +
            "|base=" + String.format(java.util.Locale.US, "%.4f", splitCandidate.baselineScore) +
            "|delta=" + String.format(java.util.Locale.US, "%.4f", splitCandidate.strategicDelta) +
            "|full=" + String.format(java.util.Locale.US, "%.4f", splitCandidate.fullScore) +
            " runner=" + moveKey(runnerCandidate.path) +
            "|base=" + String.format(java.util.Locale.US, "%.4f", runnerCandidate.baselineScore) +
            "|delta=" + String.format(java.util.Locale.US, "%.4f", runnerCandidate.strategicDelta) +
            "|full=" + String.format(java.util.Locale.US, "%.4f", runnerCandidate.fullScore) +
            " split_excess=" + splitFeatures[2] + " runner_excess=" + runnerFeatures[2]
    )
    check(splitCandidate.path.size == 2 && runnerCandidate.path.size == 2) {
        "stack split and runner alternatives must consume the same two-die full turn"
    }
    val stackTopFive = stackCandidates.sortedByDescending { it.fullScore }.take(5)
    println("FOUR_CHECKER_STACK_TOP5 " + stackTopFive.joinToString(" || ") { candidate ->
        moveKey(candidate.path) + "|base=" +
            String.format(java.util.Locale.US, "%.4f", candidate.baselineScore) +
            "|delta=" + String.format(java.util.Locale.US, "%.4f", candidate.strategicDelta) +
            "|full=" + String.format(java.util.Locale.US, "%.4f", candidate.fullScore)
    })
    check(splitCandidate.fullScore > runnerCandidate.fullScore) {
        "strategic evaluator must rank the legal stack-splitting alternative above the runner"
    }
    check(splitCandidate.strategicDelta.isFinite() && runnerCandidate.strategicDelta.isFinite())

    val exportedSnapshotPath = System.getProperty("cosmos.mega.teacher.ranker.snapshot")
    if (!exportedSnapshotPath.isNullOrBlank()) {
        val exported = MegaTeacherActionRanker.deserialize(java.io.File(exportedSnapshotPath).readText())
        val expectedPlanId = System.getProperty("cosmos.mega.teacher.ranker.expectedPlanId")
        val expectedTrainingHash = System.getProperty("cosmos.mega.teacher.ranker.expectedTrainingDataSha256")
        if (!expectedPlanId.isNullOrBlank()) check(exported.planId == expectedPlanId)
        if (!expectedTrainingHash.isNullOrBlank()) check(exported.trainingDataSha256 == expectedTrainingHash)
        val exportedScore = exported.scoreCandidate(
            position, Side.WHITE, listOf(1, 2), 0, false, whitePath
        )
        check(exportedScore.isFinite()) { "exported model returned a non-finite score" }
        println(
            "EXPORTED_RANKER_PASS planId=${exported.planId}" +
                " trainingDataSha256=${exported.trainingDataSha256}" +
                " checkpointSha256=${exported.checkpointSha256}" +
                " sampleScore=$exportedScore"
        )
    }

    println("MEGA_TEACHER_RANKER_CONTRACT_PASS: parser, 294-feature parity, both sides, bear-off, scalar inference, Alice ablation and legal reranking")
}
