package ru.cosmosa27.backgammon

import kotlin.random.Random

/**
 * Парный тест обученной сети против действующего бота 5-го уровня.
 * В каждой паре используются одинаковые последовательности костей,
 * а стороны нейросети меняются местами.
 */
internal object PairedTournament {
    data class Report(
        val games: Int,
        val completedGames: Int,
        val neuralWins: Int,
        val baselineWins: Int,
        val neuralWhiteWins: Int,
        val neuralBlackWins: Int,
        val neuralMars: Int,
        val neuralHomeMars: Int,
        val neuralCox: Int,
        val averageTurns: Double
    )

    private data class GameResult(
        val winner: Side,
        val resultType: GameResultType,
        val turns: Int
    )

    data class ChampionReport(
        val games: Int,
        val completedGames: Int,
        val candidateWins: Int,
        val orionWins: Int,
        val winRate: Double,
        val confidenceLower95: Double,
        val qualifiesAsChampion: Boolean,
        val averageTurns: Double,
        val candidateWhiteWins: Int,
        val candidateBlackWins: Int,
        val tiedPairs: Int,
        val decisivePairs: Int
    )

    /**
     * Paired-seed, color-swapped head-to-head: V2 candidate versus frozen Orion128.
     * This reports a champion decision only when the 95% Wilson lower bound exceeds 50%.
     */
    fun runAgainstOrion(candidateSnapshot: String, orionSnapshot: String, games: Int = 100, seed: Int = 42, maxTurnsPerGame: Int = 700): ChampionReport =
        runAgainstOrionModels(NeuralValueNetworkV2.deserialize(candidateSnapshot), NeuralPositionEvaluator.deserialize(orionSnapshot), games, seed, maxTurnsPerGame)

    /** Zero-training control: import the frozen Orion weights into V2 without optimizer updates. */
    fun runOrionV0AgainstOrion(orionSnapshot: String, games: Int = 100, seed: Int = 42, maxTurnsPerGame: Int = 700): ChampionReport =
        runAgainstOrionModels(NeuralValueNetworkV2.fromOrionSnapshot(orionSnapshot), NeuralPositionEvaluator.deserialize(orionSnapshot), games, seed, maxTurnsPerGame)

    /** Head-to-head between two native V2 checkpoints (e.g. V3 challenger vs V2 champion). */
    fun runAgainstV2(
        candidateSnapshot: String,
        championSnapshot: String,
        games: Int = 400,
        seed: Int = 42,
        maxTurnsPerGame: Int = 700,
        searchDepth: Int = 1
    ): ChampionReport {
        require(searchDepth >= 1)
        return runAgainstOrionModels(
            NeuralValueNetworkV2.deserialize(candidateSnapshot),
            NeuralValueNetworkV2.deserialize(championSnapshot),
            games, seed, maxTurnsPerGame, searchDepth
        )
    }

    /**
     * Paired-seed A/B: the same frozen V5 evaluator and depth-2 search on both sides;
     * only the candidate side receives the exported Mega Teacher root reranker.
     */
    fun runMegaTeacherAgainstV5(
        v5Snapshot: String,
        teacherSnapshot: String,
        games: Int = 100,
        seed: Int = 42,
        maxTurnsPerGame: Int = 700,
        searchDepth: Int = 2,
        teacherWeight: Double = 0.10
    ): ChampionReport {
        require(searchDepth >= 1)
        require(teacherWeight in 0.0..1.0)
        val frozenV5 = NeuralValueNetworkV2.deserialize(v5Snapshot)
        val teacher = MegaTeacherActionRanker.deserialize(teacherSnapshot)
        return runAgainstOrionModels(
            candidate = frozenV5,
            baseline = frozenV5,
            games = games,
            seed = seed,
            maxTurnsPerGame = maxTurnsPerGame,
            searchDepth = searchDepth,
            teacher = teacher,
            teacherWeight = teacherWeight
        )
    }

    private fun runAgainstOrionModels(
        candidate: NeuralValueNetworkV2,
        baseline: PositionValueEvaluator,
        games: Int,
        seed: Int,
        maxTurnsPerGame: Int,
        searchDepth: Int = 1,
        teacher: MegaTeacherActionRanker? = null,
        teacherWeight: Double = 0.10
    ): ChampionReport {
        require(games >= 2 && games % 2 == 0) { "Games must be even for paired color swaps" }
        require(teacherWeight in 0.0..1.0)
        var completed = 0
        var candidateWins = 0
        var orionWins = 0
        var candidateWhiteWins = 0
        var candidateBlackWins = 0
        var totalTurns = 0
        var tiedPairs = 0
        var decisivePairs = 0
        repeat(games / 2) { pair ->
            val pairSeed = seed + pair * 104729
            val winsBeforePair = candidateWins
            for (candidateSide in listOf(Side.WHITE, Side.BLACK)) {
                val result = playCandidateAgainstOrion(
                    candidate, baseline, candidateSide, Random(pairSeed), maxTurnsPerGame,
                    searchDepth, teacher, teacherWeight
                ) ?: continue
                completed++
                totalTurns += result.second
                if (result.first == candidateSide) {
                    candidateWins++
                    if (candidateSide == Side.WHITE) candidateWhiteWins++ else candidateBlackWins++
                } else {
                    orionWins++
                }
            }
            if (candidateWins - winsBeforePair == 1) tiedPairs++ else decisivePairs++
        }
        lastPairSplit = tiedPairs to decisivePairs
        val winRate = if (completed == 0) 0.0 else candidateWins.toDouble() / completed
        val lower = wilsonLowerBound(candidateWins, completed)
        return ChampionReport(
            games = games,
            completedGames = completed,
            candidateWins = candidateWins,
            orionWins = orionWins,
            winRate = winRate,
            confidenceLower95 = lower,
            qualifiesAsChampion = completed == games && lower > 0.5,
            averageTurns = if (completed == 0) 0.0 else totalTurns.toDouble() / completed,
            candidateWhiteWins = candidateWhiteWins,
            candidateBlackWins = candidateBlackWins,
            tiedPairs = tiedPairs,
            decisivePairs = decisivePairs
        )
    }

    internal var lastPairSplit: Pair<Int, Int> = 0 to 0
        private set

    internal fun wilsonLowerBound(wins: Int, games: Int): Double {
        require(wins in 0..games && games >= 0)
        if (games == 0) return 0.0
        val z = 1.959963984540054
        val n = games.toDouble()
        val p = wins.toDouble() / n
        val z2 = z * z
        val denominator = 1.0 + z2 / n
        val center = p + z2 / (2.0 * n)
        val margin = z * kotlin.math.sqrt((p * (1.0 - p) / n) + z2 / (4.0 * n * n))
        return (center - margin) / denominator
    }

    private fun playCandidateAgainstOrion(
        candidate: NeuralValueNetworkV2,
        baseline: PositionValueEvaluator,
        candidateSide: Side,
        random: Random,
        maxTurns: Int,
        searchDepth: Int = 1,
        teacher: MegaTeacherActionRanker? = null,
        teacherWeight: Double = 0.10
    ): Pair<Side, Int>? {
        var position = Position.initial()
        var openingA = random.nextInt(1, 7)
        var openingB = random.nextInt(1, 7)
        while (openingA == openingB) {
            openingA = random.nextInt(1, 7)
            openingB = random.nextInt(1, 7)
        }
        val openingSide = if (openingA > openingB) Side.WHITE else Side.BLACK
        var side = openingSide
        var secondPlayerFirstTurnPending = true
        var dice = listOf(openingA, openingB)
        var turns = 0

        while (turns < maxTurns) {
            val isDouble = dice.distinct().size == 1
            val isSecondFirst = secondPlayerFirstTurnPending && side == openingSide.opponent()
            val allowTwoFromHead = isSecondFirst && isDouble && dice[0] in setOf(3, 4, 6)
            if (isSecondFirst) secondPlayerFirstTurnPending = false

            var paths = Rules.legalMovePaths(position, side, dice, 0, allowTwoFromHead)
            var remainingDice = dice.toMutableList()
            var headMoves = 0
            var guard = 0
            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && guard++ < 4) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break
                val evaluator: PositionValueEvaluator =
                    if (side == candidateSide) candidate else baseline
                val chosen = if (side == candidateSide && teacher != null) {
                    NeuralExpectiminimax.chooseMoveWithTeacher(
                        position = position,
                        side = side,
                        dice = remainingDice,
                        headMoves = headMoves,
                        allowTwoFromHead = allowTwoFromHead,
                        legalFirstMoves = legalFirstMoves,
                        evaluator = evaluator,
                        teacher = teacher,
                        teacherWeight = teacherWeight,
                        depth = searchDepth
                    )
                } else {
                    NeuralExpectiminimax.chooseMove(
                        position = position,
                        side = side,
                        dice = remainingDice,
                        headMoves = headMoves,
                        allowTwoFromHead = allowTwoFromHead,
                        legalFirstMoves = legalFirstMoves,
                        evaluator = evaluator,
                        depth = searchDepth
                    )
                }
                val matching = paths.filter { it.firstOrNull() == chosen }
                if (matching.isEmpty()) break
                position = Rules.apply(position, side, chosen)
                paths = matching.map { it.drop(1) }
                remainingDice.remove(chosen.die)
                if (chosen.from == side.head) headMoves++
                if (position.off(side) >= 15) return side to (turns + 1)
            }
            turns++
            side = side.opponent()
            val a = random.nextInt(1, 7)
            val b = random.nextInt(1, 7)
            dice = if (a == b) listOf(a, a, a, a) else listOf(a, b)
        }
        return null
    }

    fun run(
        modelSnapshot: String,
        games: Int = 400,
        seed: Int = 20261206,
        maxTurnsPerGame: Int = 700,
        opponentDifficulty: Int = 5,
        selfPlay: Boolean = false
    ): Report {
        require(games >= 2 && games % 2 == 0) { "Games must be an even number for paired color swaps" }
        val evaluator = NeuralPositionEvaluator.deserialize(modelSnapshot)
        var completed = 0
        var neuralWins = 0
        var baselineWins = 0
        var neuralWhiteWins = 0
        var neuralBlackWins = 0
        var neuralMars = 0
        var neuralHomeMars = 0
        var neuralCox = 0
        var totalTurns = 0

        repeat(games / 2) { pair ->
            val pairSeed = seed + pair * 104729
            for (neuralSide in listOf(Side.WHITE, Side.BLACK)) {
                val result = playGame(
                    evaluator = evaluator,
                    neuralSide = neuralSide,
                    random = Random(pairSeed),
                    maxTurns = maxTurnsPerGame,
                    opponentDifficulty = opponentDifficulty,
                    selfPlay = selfPlay
                ) ?: continue

                completed++
                totalTurns += result.turns
                if (result.winner == neuralSide) {
                    neuralWins++
                    if (neuralSide == Side.WHITE) neuralWhiteWins++ else neuralBlackWins++
                    when (result.resultType) {
                        GameResultType.MARS -> neuralMars++
                        GameResultType.HOME_MARS -> neuralHomeMars++
                        GameResultType.COX -> neuralCox++
                        GameResultType.ORDINARY -> Unit
                    }
                } else {
                    baselineWins++
                }
            }
        }

        return Report(
            games = games,
            completedGames = completed,
            neuralWins = neuralWins,
            baselineWins = baselineWins,
            neuralWhiteWins = neuralWhiteWins,
            neuralBlackWins = neuralBlackWins,
            neuralMars = neuralMars,
            neuralHomeMars = neuralHomeMars,
            neuralCox = neuralCox,
            averageTurns = if (completed == 0) 0.0 else totalTurns.toDouble() / completed
        )
    }

    private fun playGame(
        evaluator: NeuralPositionEvaluator,
        neuralSide: Side,
        random: Random,
        maxTurns: Int,
        opponentDifficulty: Int,
        selfPlay: Boolean
    ): GameResult? {
        Bot.resetOpponentStyle()
        var position = Position.initial()

        var openingA = random.nextInt(1, 7)
        var openingB = random.nextInt(1, 7)
        while (openingA == openingB) {
            openingA = random.nextInt(1, 7)
            openingB = random.nextInt(1, 7)
        }
        var side = if (openingA > openingB) Side.WHITE else Side.BLACK
        val openingSide = side
        var secondPlayerFirstTurnPending = true
        var dice = listOf(openingA, openingB)
        var turns = 0

        while (turns < maxTurns) {
            val isDouble = dice.distinct().size == 1
            val isSecondPlayersFirstTurn =
                secondPlayerFirstTurnPending && side == openingSide.opponent()
            val allowTwoFromHead = isSecondPlayersFirstTurn &&
                isDouble && dice[0] in setOf(3, 4, 6)
            if (isSecondPlayersFirstTurn) secondPlayerFirstTurnPending = false

            var headMoves = 0
            var paths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            var remainingDice = dice.toMutableList()
            var moveGuard = 0

            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && moveGuard++ < 4) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break

                val chosen = if (side == neuralSide || selfPlay) {
                    NeuralExpectiminimax.chooseMove(
                        position = position,
                        side = side,
                        dice = remainingDice,
                        headMoves = headMoves,
                        allowTwoFromHead = allowTwoFromHead,
                        legalFirstMoves = legalFirstMoves,
                        evaluator = evaluator,
                        depth = 1
                    )
                } else {
                    Bot.chooseMove(
                        position = position,
                        side = side,
                        moves = legalFirstMoves,
                        dice = remainingDice,
                        headMoves = headMoves,
                        difficulty = opponentDifficulty,
                        allowTwoFromHead = allowTwoFromHead
                    )
                }

                val matching = paths.filter { it.firstOrNull() == chosen }
                if (matching.isEmpty()) break
                position = Rules.apply(position, side, chosen)
                paths = matching.map { it.drop(1) }
                remainingDice.remove(chosen.die)
                if (chosen.from == side.head) headMoves++

                if (position.off(side) >= 15) {
                    Bot.resetOpponentStyle()
                    return GameResult(
                        winner = side,
                        resultType = Rules.classifyResult(position, side.opponent()),
                        turns = turns + 1
                    )
                }
            }

            turns++
            side = side.opponent()
            val a = random.nextInt(1, 7)
            val b = random.nextInt(1, 7)
            dice = if (a == b) listOf(a, a, a, a) else listOf(a, b)
        }

        Bot.resetOpponentStyle()
        return null
    }
}
