package ru.cosmosa27.backgammon

import kotlin.random.Random

/**
 * Offline training arena for long narde.
 *
 * The candidate learns from complete games against itself, Bot 5, a search-based
 * heuristic teacher, and an optional frozen previous champion. Only the candidate
 * evaluator is updated. All game transitions use production Rules.
 *
 * This is an experimental training component; it is not connected to the live bot.
 */
internal object CosmosArenaTrainer {
    enum class Opponent { SELF_PLAY, BOT5, SEARCH_TEACHER, PREVIOUS_CHAMPION }

    data class Config(
        val games: Int,
        val seed: Int = 20261210,
        val maxTurnsPerGame: Int = 700,
        val hidden: Int = 128,
        val searchDepth: Int = 1,
        val teacherPlies: Int = 2,
        val lambda: Double = 0.70,
        val learningRate: Double = 0.00015,
        val replayCapacity: Int = 20_000,
        val replayBatchSize: Int = 512
    ) {
        init {
            require(games > 0)
            require(maxTurnsPerGame > 0)
            require(hidden in 1..512)
            require(searchDepth in 1..2)
            require(teacherPlies in 1..3)
            require(lambda in 0.0..1.0)
            require(learningRate > 0.0)
            require(replayCapacity > 0)
            require(replayBatchSize > 0)
        }
    }

    data class Report(
        val requestedGames: Int,
        val completedGames: Int,
        val positions: Int,
        val learnerPositions: Int,
        val selfPlayGames: Int,
        val bot5Games: Int,
        val searchTeacherGames: Int,
        val previousChampionGames: Int,
        val whiteWins: Int,
        val blackWins: Int,
        val averageTurns: Double,
        val meanSquaredTrainingError: Double,
        val modelSnapshot: String,
        val initializedFromCheckpoint: Boolean
    )

    private data class TurnSample(
        val features: FloatArray,
        val side: Side,
        val learnerDecision: Boolean
    )

    private data class Episode(
        val winner: Side,
        val turns: Int,
        val samples: List<TurnSample>
    )

    private data class LabeledSample(val features: FloatArray, val target: Double)

    private enum class Agent { LEARNER, BOT5, SEARCH_TEACHER, PREVIOUS_CHAMPION }

    /**
     * Trains a candidate using alternating-side TD(lambda) targets.
     *
     * A previous champion is frozen and used only as an opponent. When absent,
     * the league still contains self-play, Bot 5 and the independent Kotlin
     * search teacher. The supplied initial checkpoint should normally be a
     * teacher-distilled snapshot rather than a random network.
     */
    fun train(
        config: Config,
        initialModelSnapshot: String? = null,
        previousChampionSnapshot: String? = null
    ): Report {
        val random = Random(config.seed)
        val learner = initialModelSnapshot?.let(NeuralPositionEvaluator::deserialize)
            ?: NeuralPositionEvaluator(hidden = config.hidden, seed = config.seed)
        val champion = previousChampionSnapshot?.let(NeuralPositionEvaluator::deserialize)
        val searchTeacher = LongNardeTeacherEvaluator(config.teacherPlies)
        val replay = ArrayDeque<LabeledSample>()

        var completed = 0
        var selfPlayGames = 0
        var bot5Games = 0
        var searchTeacherGames = 0
        var previousChampionGames = 0
        var whiteWins = 0
        var blackWins = 0
        var totalTurns = 0
        var positions = 0
        var learnerPositions = 0
        var errorSum = 0.0
        var updates = 0

        repeat(config.games) { gameIndex ->
            val opponent = when {
                gameIndex % 4 == 0 -> Opponent.SELF_PLAY
                gameIndex % 4 == 1 -> Opponent.BOT5
                gameIndex % 4 == 2 -> Opponent.SEARCH_TEACHER
                champion != null -> Opponent.PREVIOUS_CHAMPION
                else -> Opponent.BOT5
            }
            val learnerSide = if (gameIndex % 2 == 0) Side.WHITE else Side.BLACK
            val episode = playGame(
                random = random,
                config = config,
                learner = learner,
                champion = champion,
                searchTeacher = searchTeacher,
                opponent = opponent,
                learnerSide = learnerSide
            ) ?: return@repeat

            completed++
            totalTurns += episode.turns
            if (episode.winner == Side.WHITE) whiteWins++ else blackWins++
            when (opponent) {
                Opponent.SELF_PLAY -> selfPlayGames++
                Opponent.BOT5 -> bot5Games++
                Opponent.SEARCH_TEACHER -> searchTeacherGames++
                Opponent.PREVIOUS_CHAMPION -> previousChampionGames++
            }

            val values = episode.samples.map { learner.valueFeatures(it.features) }
            val targets = computeLambdaTargets(
                values = values,
                sides = episode.samples.map { it.side },
                winner = episode.winner,
                lambda = config.lambda
            )
            for (index in episode.samples.indices) {
                val sample = episode.samples[index]
                if (!sample.learnerDecision) continue
                replay.addLast(LabeledSample(sample.features, targets[index]))
                learnerPositions++
            }
            positions += episode.samples.size
            while (replay.size > config.replayCapacity) replay.removeFirst()

            val batchCount = minOf(config.replayBatchSize, replay.size)
            val replaySnapshot = replay.toList()
            repeat(batchCount) {
                val sample = replaySnapshot[random.nextInt(replaySnapshot.size)]
                errorSum += learner.trainFeatures(
                    sample.features, sample.target, config.learningRate
                )
                updates++
            }
        }

        require(completed > 0) {
            "No complete games. Increase maxTurnsPerGame or inspect game simulation."
        }
        require(learnerPositions > 0) { "No learner decisions were collected." }

        return Report(
            requestedGames = config.games,
            completedGames = completed,
            positions = positions,
            learnerPositions = learnerPositions,
            selfPlayGames = selfPlayGames,
            bot5Games = bot5Games,
            searchTeacherGames = searchTeacherGames,
            previousChampionGames = previousChampionGames,
            whiteWins = whiteWins,
            blackWins = blackWins,
            averageTurns = totalTurns.toDouble() / completed,
            meanSquaredTrainingError = if (updates == 0) 0.0 else errorSum / updates,
            modelSnapshot = learner.serialize(),
            initializedFromCheckpoint = initialModelSnapshot != null
        )
    }

    /**
     * Returns targets from each state's side-to-move perspective.
     * With lambda=1 this is the alternating-sign terminal return.
     * With lambda=0 this is one-step TD bootstrap from the next position.
     */
    internal fun computeLambdaTargets(
        values: List<Double>,
        sides: List<Side>,
        winner: Side,
        lambda: Double
    ): DoubleArray {
        require(values.isNotEmpty())
        require(values.size == sides.size)
        require(values.all { it in -1.0..1.0 })
        require(lambda in 0.0..1.0)

        val targets = DoubleArray(values.size)
        val last = values.lastIndex
        targets[last] = if (sides[last] == winner) 1.0 else -1.0
        for (index in last - 1 downTo 0) {
            val oneStepBootstrap = -values[index + 1]
            val sampledContinuation = -targets[index + 1]
            targets[index] = (1.0 - lambda) * oneStepBootstrap +
                lambda * sampledContinuation
        }
        return targets
    }

    private fun playGame(
        random: Random,
        config: Config,
        learner: NeuralPositionEvaluator,
        champion: NeuralPositionEvaluator?,
        searchTeacher: PositionValueEvaluator,
        opponent: Opponent,
        learnerSide: Side
    ): Episode? {
        Bot.resetOpponentStyle()
        var position = Position.initial()
        var first = random.nextInt(1, 7)
        var second = random.nextInt(1, 7)
        while (first == second) {
            first = random.nextInt(1, 7)
            second = random.nextInt(1, 7)
        }
        var side = if (first > second) Side.WHITE else Side.BLACK
        val openingSide = side
        var secondPlayerFirstTurnPending = true
        var dice = listOf(first, second)
        var turns = 0
        val samples = mutableListOf<TurnSample>()

        while (turns < config.maxTurnsPerGame) {
            val agent = agentFor(side, opponent, learnerSide)
            val learnerDecision = agent == Agent.LEARNER
            samples += TurnSample(
                features = NeuralPositionEvaluator.encode(position, side),
                side = side,
                learnerDecision = learnerDecision
            )

            val isDouble = dice.distinct().size == 1
            val isSecondPlayersFirstTurn =
                secondPlayerFirstTurnPending && side == openingSide.opponent()
            val allowTwoFromHead = isSecondPlayersFirstTurn &&
                isDouble && dice.first() in setOf(3, 4, 6)
            if (isSecondPlayersFirstTurn) secondPlayerFirstTurnPending = false

            var headMoves = 0
            var paths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            val remainingDice = dice.toMutableList()
            var moveGuard = 0

            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && moveGuard++ < 4) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break

                val evaluator: PositionValueEvaluator? = when (agent) {
                    Agent.LEARNER -> learner
                    Agent.PREVIOUS_CHAMPION -> champion
                    Agent.SEARCH_TEACHER -> searchTeacher
                    Agent.BOT5 -> null
                }
                val chosen = if (evaluator != null) {
                    NeuralExpectiminimax.chooseMove(
                        position = position,
                        side = side,
                        dice = remainingDice,
                        headMoves = headMoves,
                        allowTwoFromHead = allowTwoFromHead,
                        legalFirstMoves = legalFirstMoves,
                        evaluator = evaluator,
                        depth = config.searchDepth
                    )
                } else {
                    Bot.chooseMove(
                        position = position,
                        side = side,
                        moves = legalFirstMoves,
                        dice = remainingDice,
                        headMoves = headMoves,
                        difficulty = 5,
                        allowTwoFromHead = allowTwoFromHead,
                        random = random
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
                    return Episode(side, turns + 1, samples)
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

    private fun agentFor(side: Side, opponent: Opponent, learnerSide: Side): Agent =
        when (opponent) {
            Opponent.SELF_PLAY -> Agent.LEARNER
            Opponent.BOT5 -> if (side == learnerSide) Agent.LEARNER else Agent.BOT5
            Opponent.SEARCH_TEACHER ->
                if (side == learnerSide) Agent.LEARNER else Agent.SEARCH_TEACHER
            Opponent.PREVIOUS_CHAMPION ->
                if (side == learnerSide) Agent.LEARNER else Agent.PREVIOUS_CHAMPION
        }
}

/** Search-based Kotlin teacher: heuristic leaf evaluation plus chance-node search. */
internal class LongNardeTeacherEvaluator(
    private val plies: Int = 2
) : PositionValueEvaluator {
    init { require(plies in 1..3) }

    override fun value(position: Position, sideToMove: Side): Double =
        value(position, sideToMove, sideToMove)

    override fun value(position: Position, sideToMove: Side, perspective: Side): Double =
        (LongNardeSearchTeacher.probability(position, sideToMove, perspective, plies) * 2.0 - 1.0)
            .coerceIn(-1.0, 1.0)
}
