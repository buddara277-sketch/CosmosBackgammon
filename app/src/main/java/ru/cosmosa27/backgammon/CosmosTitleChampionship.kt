package ru.cosmosa27.backgammon

import kotlin.random.Random

/**
 * Five-player title championship. Bot5 and frozen Alice64 are judge baselines only.
 * Contestants never train or mutate during the 1,200-game title series.
 */
internal object CosmosTitleChampionship {
    enum class Agent(val title: String) {
        BOT5_PRO("Bot5 Pro"),
        ORION128("Orion128"),
        ALICE_TRAIN("Alice-Train"),
        NOVA64("Nova64"),
        AIKA256("Aika256"),
        BOT5_BASELINE("Bot5"),
        ALICE64_BASELINE("Alice64")
    }

    private val contestants = listOf(
        Agent.BOT5_PRO,
        Agent.ORION128,
        Agent.ALICE_TRAIN,
        Agent.NOVA64,
        Agent.AIKA256
    )

    data class Models(
        val nova64: NeuralPositionEvaluator,
        val orion128: NeuralPositionEvaluator,
        val aliceTrain: NeuralPositionEvaluator,
        val aika256: NeuralPositionEvaluator,
        val frozenAlice64: AliceEnsembleEvaluator
    )

    data class GameResult(
        val winner: Agent,
        val winnerSide: Side,
        val mars: Boolean,
        val turns: Int
    )

    data class MatchResult(
        val round: Int,
        val champion: Agent,
        val challenger: Agent,
        val championWins: Int,
        val challengerWins: Int,
        val championWhiteWins: Int,
        val championBlackWins: Int,
        val challengerWhiteWins: Int,
        val challengerBlackWins: Int,
        val championMars: Int,
        val challengerMars: Int,
        val averageTurns: Double
    )

    data class RoundResult(
        val round: Int,
        val championBefore: Agent,
        val championAfter: Agent,
        val matches: List<MatchResult>,
        val judgeReason: String
    )

    data class Report(
        val requestedRounds: Int,
        val completedGames: Int,
        val currentChampion: Agent,
        val rounds: List<RoundResult>,
        val ledger: String,
        val judgeScores: Map<Agent, Double>
    ) {
        fun asText(): String = buildString {
            appendLine("COSMOS FIVE-PLAYER TITLE CHAMPIONSHIP")
            appendLine("participants=" + CosmosTitleChampionship.contestants.joinToString(",") { it.title })
            appendLine("initialChampion=Bot5 Pro")
            appendLine("requestedRounds=$requestedRounds")
            appendLine("completedRounds=${rounds.size}")
            appendLine("gamesPerRound=${CosmosChampionshipLedger.GAMES_PER_ROUND}")
            appendLine("completedChampionshipGames=$completedGames")
            appendLine("targetChampionshipGames=${CosmosChampionshipLedger.TOTAL_GAMES}")
            appendLine("currentChampion=${currentChampion.title}")
            appendLine("judge=LongNardeSearchTeacher fixed 1-ply; fixed paired position/dice suite")
            appendLine()
            appendLine("INDEPENDENT_JUDGE_SCORES")
            for ((agent, score) in judgeScores.entries.sortedBy { it.key.title }) {
                appendLine(agent.title + "\t" + score)
            }
            appendLine()
            appendLine("EXTERNAL_BASELINES_NOT_IN_STANDINGS")
            appendLine("Bot5\t" + judgeScores[Agent.BOT5_BASELINE])
            appendLine("Alice64\t" + judgeScores[Agent.ALICE64_BASELINE])
            appendLine()
            appendLine("ROUND_RESULTS")
            for (round in rounds) {
                appendLine(
                    "ROUND ${round.round}\tbefore=${round.championBefore.title}" +
                        "\tafter=${round.championAfter.title}\t${round.judgeReason}"
                )
                for (match in round.matches) {
                    appendLine(
                        "${match.champion.title} vs ${match.challenger.title}" +
                            "\t${match.championWins}-${match.challengerWins}" +
                            "\twhite=${match.championWhiteWins}:${match.challengerWhiteWins}" +
                            "\tblack=${match.championBlackWins}:${match.challengerBlackWins}" +
                            "\tmars=${match.championMars}:${match.challengerMars}" +
                            "\tavgTurns=${match.averageTurns}"
                    )
                }
            }
            appendLine()
            appendLine("TITLE_LEDGER")
            append(ledger)
        }
    }

    private data class JudgePosition(val position: Position, val side: Side)

    private data class JudgeDecision(val winner: Agent, val reason: String)

    fun run(
        snapshots: Map<Agent, String>,
        frozenAliceSnapshot: String,
        rounds: Int = CosmosChampionshipLedger.TOTAL_ROUNDS,
        seed: Int = 20261209,
        maxTurnsPerGame: Int = 700,
        onRoundCompleted: (String) -> Unit = {}
    ): Report {
        require(rounds in 1..CosmosChampionshipLedger.TOTAL_ROUNDS)
        require(maxTurnsPerGame > 0)
        val required = setOf(
            Agent.NOVA64, Agent.ORION128, Agent.ALICE_TRAIN, Agent.AIKA256
        )
        require(snapshots.keys.containsAll(required)) {
            "Missing neural snapshots: ${required - snapshots.keys}"
        }

        val models = Models(
            nova64 = NeuralPositionEvaluator.deserialize(snapshots.getValue(Agent.NOVA64)),
            orion128 = NeuralPositionEvaluator.deserialize(snapshots.getValue(Agent.ORION128)),
            aliceTrain = NeuralPositionEvaluator.deserialize(snapshots.getValue(Agent.ALICE_TRAIN)),
            aika256 = NeuralPositionEvaluator.deserialize(snapshots.getValue(Agent.AIKA256)),
            frozenAlice64 = AliceEnsembleEvaluator.deserialize(frozenAliceSnapshot)
        )

        // This fixed test suite and judge are created once. They never train or change
        // while the contestants play the 30 championship rounds.
        val judgeScores = evaluateIndependentJudge(models, seed xor 0x4A554447)
        val ledger = CosmosChampionshipLedger.start("Bot5 Pro")
        val results = mutableListOf<RoundResult>()
        var completedGames = 0

        repeat(rounds) { roundIndex ->
            val incumbent = contestants.first { it.title == ledger.champion }
            val challengers = contestants.filter { it != incumbent }
            val matches = challengers.map { challenger ->
                playMatch(
                    round = roundIndex + 1,
                    champion = incumbent,
                    challenger = challenger,
                    models = models,
                    seed = seed,
                    maxTurns = maxTurnsPerGame
                )
            }
            val decision = IndependentChampionshipJudge.decide(
                incumbent = incumbent,
                matches = matches,
                judgeScores = judgeScores
            )
            completedGames += CosmosChampionshipLedger.GAMES_PER_ROUND
            ledger.recordRound(
                totalGames = completedGames.toLong(),
                gamesInRound = CosmosChampionshipLedger.GAMES_PER_ROUND,
                winner = decision.winner.title
            )
            val roundResult = RoundResult(
                round = roundIndex + 1,
                championBefore = incumbent,
                championAfter = decision.winner,
                matches = matches,
                judgeReason = decision.reason
            )
            results += roundResult
            val partial = Report(
                requestedRounds = rounds,
                completedGames = completedGames,
                currentChampion = decision.winner,
                rounds = results.toList(),
                ledger = ledger.asText(),
                judgeScores = judgeScores
            )
            onRoundCompleted(partial.asText())
        }

        return Report(
            requestedRounds = rounds,
            completedGames = completedGames,
            currentChampion = contestants.first { it.title == ledger.champion },
            rounds = results.toList(),
            ledger = ledger.asText(),
            judgeScores = judgeScores
        )
    }

    private fun playMatch(
        round: Int,
        champion: Agent,
        challenger: Agent,
        models: Models,
        seed: Int,
        maxTurns: Int
    ): MatchResult {
        var championWins = 0
        var challengerWins = 0
        var championWhiteWins = 0
        var championBlackWins = 0
        var challengerWhiteWins = 0
        var challengerBlackWins = 0
        var championMars = 0
        var challengerMars = 0
        var totalTurns = 0L

        repeat(CosmosChampionshipLedger.GAMES_PER_MATCHUP / 2) { pair ->
            val pairSeed = seed.toLong() +
                round.toLong() * 1_000_003L +
                champion.ordinal.toLong() * 10_007L +
                challenger.ordinal.toLong() * 104_729L +
                pair.toLong() * 130_363L

            val championWhite = playGame(
                champion, challenger, true, pairSeed, models, maxTurns
            )
            val challengerWhite = playGame(
                champion, challenger, false, pairSeed, models, maxTurns
            )

            for (game in listOf(championWhite, challengerWhite)) {
                totalTurns += game.turns
                if (game.winner == champion) {
                    championWins++
                    if (game.winnerSide == Side.WHITE) championWhiteWins++ else championBlackWins++
                    if (game.mars) championMars++
                } else {
                    challengerWins++
                    if (game.winnerSide == Side.WHITE) challengerWhiteWins++ else challengerBlackWins++
                    if (game.mars) challengerMars++
                }
            }
        }

        return MatchResult(
            round = round,
            champion = champion,
            challenger = challenger,
            championWins = championWins,
            challengerWins = challengerWins,
            championWhiteWins = championWhiteWins,
            championBlackWins = championBlackWins,
            challengerWhiteWins = challengerWhiteWins,
            challengerBlackWins = challengerBlackWins,
            championMars = championMars,
            challengerMars = challengerMars,
            averageTurns = totalTurns.toDouble() / CosmosChampionshipLedger.GAMES_PER_MATCHUP
        )
    }

    private fun playGame(
        first: Agent,
        second: Agent,
        firstAsWhite: Boolean,
        seed: Long,
        models: Models,
        maxTurns: Int
    ): GameResult {
        Bot.resetOpponentStyle()
        val diceRandom = Random(seed)
        val moveRandom = Random(seed xor 0x5EED5EEDL)
        var position = Position.initial()
        var openingA = diceRandom.nextInt(1, 7)
        var openingB = diceRandom.nextInt(1, 7)
        while (openingA == openingB) {
            openingA = diceRandom.nextInt(1, 7)
            openingB = diceRandom.nextInt(1, 7)
        }
        val openingSide = if (openingA > openingB) Side.WHITE else Side.BLACK
        var side = openingSide
        var secondPlayersFirstTurnPending = true
        var dice = listOf(openingA, openingB)
        var turns = 0

        while (turns < maxTurns) {
            val isDouble = dice.distinct().size == 1
            val isSecondPlayersFirstTurn =
                secondPlayersFirstTurnPending && side == openingSide.opponent()
            val allowTwoFromHead = isSecondPlayersFirstTurn &&
                isDouble && dice[0] in setOf(3, 4, 6)
            if (isSecondPlayersFirstTurn) secondPlayersFirstTurnPending = false

            var headMoves = 0
            var paths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            val remainingDice = dice.toMutableList()
            var guard = 0
            while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && guard++ < 4) {
                val legalFirstMoves = paths.mapNotNull { it.firstOrNull() }.distinct()
                if (legalFirstMoves.isEmpty()) break
                val player = playerAt(side, first, second, firstAsWhite)
                val chosen = chooseMove(
                    player, position, side, remainingDice, headMoves,
                    allowTwoFromHead, legalFirstMoves, models, moveRandom
                )
                val matching = paths.filter { it.firstOrNull() == chosen }
                if (matching.isEmpty()) error(player.title + " selected a move outside legal paths")
                position = Rules.apply(position, side, chosen)
                paths = matching.map { it.drop(1) }
                check(remainingDice.remove(chosen.die)) { "Chosen die was not available" }
                if (chosen.from == side.head) headMoves++

                if (position.off(side) >= 15) {
                    Bot.resetOpponentStyle()
                    val classification = Rules.classifyResult(position, side.opponent())
                    return GameResult(
                        winner = player,
                        winnerSide = side,
                        mars = classification.points > 1,
                        turns = turns + 1
                    )
                }
            }

            turns++
            side = side.opponent()
            val a = diceRandom.nextInt(1, 7)
            val b = diceRandom.nextInt(1, 7)
            dice = if (a == b) listOf(a, a, a, a) else listOf(a, b)
        }
        Bot.resetOpponentStyle()
        error("Game exceeded maxTurns=$maxTurns for ${first.title} vs ${second.title}")
    }

    private fun playerAt(
        side: Side,
        first: Agent,
        second: Agent,
        firstAsWhite: Boolean
    ): Agent {
        val firstSide = if (firstAsWhite) Side.WHITE else Side.BLACK
        return if (side == firstSide) first else second
    }

    private fun chooseMove(
        agent: Agent,
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        legalMoves: List<Move>,
        models: Models,
        random: Random
    ): Move = when (agent) {
        Agent.BOT5_PRO -> Bot5Pro.chooseMove(
            position, side, legalMoves, dice, headMoves, allowTwoFromHead
        )
        Agent.NOVA64 -> NeuralExpectiminimax.chooseMove(
            position, side, dice, headMoves, allowTwoFromHead,
            legalMoves, models.nova64, depth = 1
        )
        Agent.ORION128 -> NeuralExpectiminimax.chooseMove(
            position, side, dice, headMoves, allowTwoFromHead,
            legalMoves, models.orion128, depth = 1
        )
        Agent.ALICE_TRAIN -> NeuralExpectiminimax.chooseMove(
            position, side, dice, headMoves, allowTwoFromHead,
            legalMoves, models.aliceTrain, depth = 1
        )
        Agent.AIKA256 -> NeuralExpectiminimax.chooseMove(
            position, side, dice, headMoves, allowTwoFromHead,
            legalMoves, models.aika256, depth = 1
        )
        Agent.BOT5_BASELINE -> Bot.chooseMove(
            position, side, legalMoves, dice, headMoves, 5,
            allowTwoFromHead, random
        )
        Agent.ALICE64_BASELINE -> NeuralExpectiminimax.chooseMove(
            position, side, dice, headMoves, allowTwoFromHead,
            legalMoves, models.frozenAlice64, depth = 1
        )
    }

    private fun evaluateIndependentJudge(models: Models, seed: Int): Map<Agent, Double> {
        val suite = buildJudgeSuite(seed)
        val rolls = NeuralExpectiminimax.allDiceOutcomes
        val agents = contestants + listOf(Agent.BOT5_BASELINE, Agent.ALICE64_BASELINE)
        val scores = linkedMapOf<Agent, Double>()

        for (agent in agents) {
            var weightedScore = 0.0
            var totalWeight = 0L
            for (case in suite) {
                for (roll in rolls) {
                    val after = applyChosenTurn(
                        agent = agent,
                        position = case.position,
                        side = case.side,
                        dice = roll.dice,
                        models = models,
                        random = Random(seed.toLong() + agent.ordinal * 1009L + totalWeight)
                    )
                    val score = LongNardeSearchTeacher.probability(
                        position = after,
                        sideToMove = case.side.opponent(),
                        perspective = case.side,
                        plies = 1
                    )
                    weightedScore += score * roll.weight
                    totalWeight += roll.weight
                }
            }
            scores[agent] = if (totalWeight == 0L) 0.5 else weightedScore / totalWeight
        }
        return scores
    }

    private fun buildJudgeSuite(seed: Int): List<JudgePosition> {
        val random = Random(seed)
        val positions = mutableListOf<JudgePosition>()
        var position = Position.initial()
        var side = Side.WHITE
        var turns = 0
        while (positions.size < 4 && turns < 300) {
            if (turns % 3 == 0) positions += JudgePosition(position, side)
            val dice = rollDice(random)
            val paths = Rules.legalMovePaths(position, side, dice, 0, false)
                .filter { it.isNotEmpty() }
            if (paths.isNotEmpty()) {
                val selected = paths[random.nextInt(paths.size)]
                for (move in selected) position = Rules.apply(position, side, move)
                if (position.off(side) >= 15 || position.off(side.opponent()) >= 15) {
                    position = Position.initial()
                    side = Side.WHITE
                } else {
                    side = side.opponent()
                }
            } else {
                side = side.opponent()
            }
            turns++
        }
        require(positions.size == 4) { "Could not generate the fixed independent judge suite" }
        return positions.flatMap { case ->
            listOf(case, JudgePosition(mirror(case.position), case.side.opponent()))
        }
    }

    private fun mirror(position: Position): Position {
        val points = MutableList(24) { 0 }
        for (index in 0 until 24) points[(index + 12) % 24] = -position.points[index]
        return Position(points, whiteOff = position.blackOff, blackOff = position.whiteOff)
    }

    private fun rollDice(random: Random): List<Int> {
        val first = random.nextInt(1, 7)
        val second = random.nextInt(1, 7)
        return if (first == second) listOf(first, first, first, first) else listOf(first, second)
    }

    private fun applyChosenTurn(
        agent: Agent,
        position: Position,
        side: Side,
        dice: List<Int>,
        models: Models,
        random: Random
    ): Position {
        var current = position
        var headMoves = 0
        var paths = Rules.legalMovePaths(current, side, dice, headMoves, false)
        val remainingDice = dice.toMutableList()
        var guard = 0
        while (paths.isNotEmpty() && paths.any { it.isNotEmpty() } && guard++ < 4) {
            val legal = paths.mapNotNull { it.firstOrNull() }.distinct()
            if (legal.isEmpty()) break
            val move = chooseMove(
                agent, current, side, remainingDice, headMoves,
                false, legal, models, random
            )
            val matching = paths.filter { it.firstOrNull() == move }
            if (matching.isEmpty()) break
            current = Rules.apply(current, side, move)
            paths = matching.map { it.drop(1) }
            remainingDice.remove(move.die)
            if (move.from == side.head) headMoves++
            if (current.off(side) >= 15) break
        }
        return current
    }

    private object IndependentChampionshipJudge {
        fun decide(
            incumbent: Agent,
            matches: List<MatchResult>,
            judgeScores: Map<Agent, Double>
        ): JudgeDecision {
            val incumbentScore = judgeScores.getValue(incumbent)
            val eligible = matches.filter { match ->
                val gameAdvantage = match.challengerWins > match.championWins
                val tiedGamesButClearJudgeEdge =
                    match.challengerWins == match.championWins &&
                        judgeScores.getValue(match.challenger) >= incumbentScore + 0.03
                val judgeAccepts = judgeScores.getValue(match.challenger) >= incumbentScore - 0.02
                (gameAdvantage || tiedGamesButClearJudgeEdge) && judgeAccepts
            }
            if (eligible.isEmpty()) {
                return JudgeDecision(
                    incumbent,
                    "incumbent defended: no challenger passed match and independent-judge criteria"
                )
            }
            val winner = eligible.maxWithOrNull(
                compareBy<MatchResult> { it.challengerWins - it.championWins }
                    .thenBy { judgeScores.getValue(it.challenger) }
                    .thenBy { it.challenger.title }
            )!!.challenger
            return JudgeDecision(
                winner,
                "new champion: best qualifying challenger by game margin, then fixed judge score"
            )
        }
    }
}
