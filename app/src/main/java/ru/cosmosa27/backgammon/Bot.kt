package ru.cosmosa27.backgammon

import kotlin.random.Random

/** Explicit Orion128 search strategy; passed per player so A/B games can run side by side. */
enum class OrionStrategy { GREEDY, FULL_TURN }

/**
 * Шесть офлайн-уровней:
 * 1 — случайный легальный ход;
 * 2 — однократные эвристики безопасности и продвижения;
 * 3 — поиск полного собственного броска;
 * 4 — вероятностная оценка ответа соперника по всем 21 броскам;
 * 5 — гроссмейстерский профиль: стратегическая оценка, вероятности и ограниченный многоходовый поиск.
 * 6 — Orion128 Greedy: нейросетевая оценка первого шага (контрольная версия).
 * 7 — Orion128 Full-turn: нейросетевая оценка полных путей текущего броска.
 *
 * Все переходы позиции выполняются только через Rules.
 */
object Bot {
    /** Фактическая ветка Orion, использованная последним вызовом (для строгих A/B-проверок). */
    internal var lastOrionStrategyUsed: OrionStrategy? = null
        private set

    private data class SearchNode(
        val position: Position,
        val dice: List<Int>,
        val headMoves: Int,
        val path: List<Move>
    )

    private data class DiceRoll(val dice: List<Int>, val weight: Int)

    private data class OpponentStyle(
        var observedMoves: Int = 0,
        var pointBuildingMoves: Int = 0,
        var homeAdvances: Int = 0
    )

    private var opponentStyle = OpponentStyle()
    /** Вызывается движком после каждого пользовательского шага. */
    fun observeOpponentMove(positionBefore: Position, side: Side, move: Move) {
        opponentStyle.observedMoves++
        if (move.to >= 0 && positionBefore.points[move.to] * side.sign > 0) {
            opponentStyle.pointBuildingMoves++
        }
        if (move.to == -1 || (move.to >= 0 && side.progress(move.to) >= 18)) {
            opponentStyle.homeAdvances++
        }
    }

    /** Откатывает наблюдение, если первый ход игрока был отменён. */
    fun unobserveOpponentMove(positionBefore: Position, side: Side, move: Move) {
        opponentStyle.observedMoves = (opponentStyle.observedMoves - 1).coerceAtLeast(0)
        if (move.to >= 0 && positionBefore.points[move.to] * side.sign > 0) {
            opponentStyle.pointBuildingMoves = (opponentStyle.pointBuildingMoves - 1).coerceAtLeast(0)
        }
        if (move.to == -1 || (move.to >= 0 && side.progress(move.to) >= 18)) {
            opponentStyle.homeAdvances = (opponentStyle.homeAdvances - 1).coerceAtLeast(0)
        }
    }

    fun resetOpponentStyle() {
        opponentStyle = OpponentStyle()
    }

    internal fun opponentStyleSamples(): Int = opponentStyle.observedMoves

    private val possibleRolls: List<DiceRoll> = buildList {
        for (first in 1..6) {
            for (second in first..6) {
                add(
                    DiceRoll(
                        if (first == second) listOf(first, first, first, first)
                        else listOf(first, second),
                        if (first == second) 1 else 2
                    )
                )
            }
        }
    }

    fun chooseMove(
        position: Position,
        side: Side,
        moves: List<Move>,
        dice: List<Int>,
        headMoves: Int,
        difficulty: Int,
        allowTwoFromHead: Boolean = false,
        random: Random = Random.Default,
        orionStrategy: OrionStrategy = if (System.getProperty("cosmos.orion.search") == "greedy") OrionStrategy.GREEDY else OrionStrategy.FULL_TURN
    ): Move {
        require(moves.isNotEmpty())
        val level = difficulty.coerceIn(1, 7)

        // 1. Новичок: простая тактика — иногда освобождает голову и строит пункты,
        // но выбирает случайно среди нескольких неплохих вариантов.
        if (level == 1) {
            val shortlist = moves.sortedByDescending { move ->
                beginnerMoveScore(position, side, move)
            }.take(minOf(3, moves.size))
            return shortlist.random(random)
        }

        // 2. Любитель: оценивает позицию после шага, безопасность и построение пунктов.
        if (level == 2) {
            return moves.maxBy { move ->
                val next = Rules.apply(position, side, move)
                evaluate(next, side) +
                    safetyBonus(next, side) +
                    moveShapeBonus(position, next, side, move) +
                    random.nextDouble(-2.5, 2.5)
            }
        }

        // 6–7. Две независимые версии Orion128: Greedy baseline и Full-turn.
        if (level == 6 || level == 7) {
            val evaluator = NeuralModelProvider.currentOrNull() ?: return ExpertSearch.chooseMove(
                position = position,
                side = side,
                dice = dice,
                headMoves = headMoves,
                allowTwoFromHead = allowTwoFromHead,
                legalFirstMoves = moves
            )

            // Strategy is explicit per call. The default still honors the legacy JVM switch,
            // while A/B benchmarks pass different strategies to two level-6 players in one game.
            if (level == 6 || orionStrategy == OrionStrategy.GREEDY) {
                lastOrionStrategyUsed = OrionStrategy.GREEDY
                var best = moves.first()
                var bestScore = Double.NEGATIVE_INFINITY
                for (move in moves) {
                    val next = Rules.apply(position, side, move)
                    val score = when {
                        next.off(side) >= 15 -> 2.0
                        next.off(side.opponent()) >= 15 -> -2.0
                        else -> -evaluator.diagnosticValue(next, side.opponent())
                    }
                    if (score > bestScore) {
                        bestScore = score
                        best = move
                    }
                }
                return best
            }

            lastOrionStrategyUsed = OrionStrategy.FULL_TURN
            val profileStartedNs = System.nanoTime()
            val paths = Rules.legalMovePaths(
                position = position,
                side = side,
                dice = dice,
                headMoves = headMoves,
                allowTwoFromHead = allowTwoFromHead
            )
            if (paths.isEmpty()) return moves.first()

            var bestPath = paths.first()
            var bestScore = Double.NEGATIVE_INFINITY
            var neuralEvaluations = 0
            for (path in paths) {
                val leaf = path.fold(position) { current, move ->
                    Rules.apply(current, side, move)
                }
                val score = when {
                    leaf.off(side) >= 15 -> 2.0
                    leaf.off(side.opponent()) >= 15 -> -2.0
                    else -> {
                        neuralEvaluations++
                        -evaluator.diagnosticValue(leaf, side.opponent())
                    }
                }
                // Строгое сравнение сохраняет первый путь при равенстве — выбор детерминирован.
                if (score > bestScore) {
                    bestScore = score
                    bestPath = path
                }
            }

            val elapsedMs = (System.nanoTime() - profileStartedNs) / 1_000_000.0
            System.err.println(
                "ORION_PROFILE level=$level strategy=FULL_TURN " +
                    "elapsedMs=${"%.3f".format(java.util.Locale.US, elapsedMs)} " +
                    "paths=${paths.size} neuralEvaluations=$neuralEvaluations"
            )
            val firstMove = bestPath.firstOrNull() ?: return moves.first()
            require(firstMove in moves) {
                "Orion128 full-turn path is out of sync with legal first moves"
            }
            return firstMove
        }

        // 5. Эксперт использует отдельный поиск полных последовательностей.
        // Не запускаем перед ним прежний beam: это лишняя работа и раннее отсечение.
        if (level == 5) {
            return ExpertSearch.chooseMove(
                position = position,
                side = side,
                dice = dice,
                headMoves = headMoves,
                allowTwoFromHead = allowTwoFromHead,
                legalFirstMoves = moves
            )
        }

        // 3. Средний и 4. Продвинутый: поиск полного текущего броска.
        val ownWidth = if (level == 3) 12 else 14
        val candidates = completeTurnBeam(
            position, side, dice, headMoves, allowTwoFromHead, ownWidth
        ).filter { it.path.firstOrNull() in moves }
        if (candidates.isEmpty()) return moves.first()

        if (level == 3) {
            return candidates.maxBy { evaluate(it.position, side) + safetyBonus(it.position, side) }
                .path.firstOrNull() ?: moves.first()
        }

        // 4. Продвинутый: ожидаемое качество позиции после ответа на все 21 бросок.
        if (level == 4) {
            val best = candidates.maxByOrNull { node ->
                expectedOpponentReply(node.position, side, replyWidth = 5)
            }
            return best?.path?.firstOrNull() ?: moves.first()
        }

        return moves.first()
    }

    private fun completeTurnBeam(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        width: Int
    ): List<SearchNode> {
        var beam = listOf(SearchNode(position, dice, headMoves, emptyList()))
        var remainingSteps = dice.size
        while (remainingSteps-- > 0) {
            val expanded = mutableListOf<SearchNode>()
            for (node in beam) {
                if (node.dice.isEmpty()) {
                    expanded += node
                    continue
                }
                val legal = Rules.legalMoves(
                    node.position, side, node.dice, node.headMoves, allowTwoFromHead
                )
                if (legal.isEmpty()) {
                    expanded += node
                    continue
                }
                for (move in legal) {
                    val rest = node.dice.toMutableList().also { it.remove(move.die) }
                    val nextHead = node.headMoves + if (move.from == side.head) 1 else 0
                    expanded += SearchNode(
                        Rules.apply(node.position, side, move),
                        rest,
                        nextHead,
                        node.path + move
                    )
                }
            }
            if (expanded.isEmpty()) break
            // Ограниченная ширина не даёт поиску разрастаться на телефоне.
            beam = expanded
                .sortedByDescending {
                    evaluate(it.position, side) + safetyBonus(it.position, side)
                }
                .take(width)
        }
        return beam.filter { it.path.isNotEmpty() }
    }

    /** Средняя оценка после наиболее неприятного для нас ответа на каждый бросок. */
    private fun expectedOpponentReply(
        position: Position,
        side: Side,
        replyWidth: Int
    ): Double {
        val opponent = side.opponent()
        var weightedScore = 0.0
        var totalWeight = 0

        for (roll in possibleRolls) {
            val replies = opponentTurnBeam(position, opponent, roll.dice, replyWidth)
            val worstForUs = replies.minOfOrNull { evaluate(it, side) }
                ?: evaluate(position, side)
            weightedScore += worstForUs * roll.weight
            totalWeight += roll.weight
        }
        return if (totalWeight == 0) evaluate(position, side)
            else weightedScore / totalWeight
    }

    /**
     * Экспертный поиск на два будущих броска:
     * случайный бросок соперника -> его сильный ответ -> наш лучший ответ.
     * Ветвление ограничено: 4 корневых варианта, лучший ответ соперника и ширина 2.
     */
    private fun expertLookahead(position: Position, side: Side): Double {
        val opponent = side.opponent()
        var weightedScore = 0.0
        var totalWeight = 0

        for (opponentRoll in possibleRolls) {
            val replies = opponentTurnBeam(
                position, opponent, opponentRoll.dice, width = 1,
                adaptToObservedStyle = true
            )
            val worstContinuation = replies.minOfOrNull { replyPosition ->
                expectedOwnContinuation(replyPosition, side)
            } ?: expectedOwnContinuation(position, side)

            weightedScore += worstContinuation * opponentRoll.weight
            totalWeight += opponentRoll.weight
        }
        return if (totalWeight == 0) evaluate(position, side)
            else weightedScore / totalWeight
    }

    /** Ожидаемая сила нашей лучшей позиции после следующего случайного броска. */
    private fun expectedOwnContinuation(position: Position, side: Side): Double {
        if (position.off(side) >= 15) return 100000.0
        if (position.off(side.opponent()) >= 15) return -100000.0

        var weightedScore = 0.0
        var totalWeight = 0
        for (roll in possibleRolls) {
            val continuations = completeTurnBeam(
                position = position,
                side = side,
                dice = roll.dice,
                headMoves = 0,
                allowTwoFromHead = false,
                width = 2
            )
            val best = continuations.maxOfOrNull { evaluate(it.position, side) }
                ?: evaluate(position, side)
            weightedScore += best * roll.weight
            totalWeight += roll.weight
        }
        return if (totalWeight == 0) evaluate(position, side)
            else weightedScore / totalWeight
    }

    private fun opponentTurnBeam(
        position: Position,
        opponent: Side,
        dice: List<Int>,
        width: Int,
        adaptToObservedStyle: Boolean = false
    ): List<Position> {
        var beam = listOf(SearchNode(position, dice, 0, emptyList()))
        var remainingSteps = dice.size
        while (remainingSteps-- > 0) {
            val expanded = mutableListOf<SearchNode>()
            for (node in beam) {
                if (node.dice.isEmpty()) {
                    expanded += node
                    continue
                }
                val legal = Rules.legalMoves(node.position, opponent, node.dice, node.headMoves)
                if (legal.isEmpty()) {
                    expanded += node
                    continue
                }
                for (move in legal) {
                    val rest = node.dice.toMutableList().also { it.remove(move.die) }
                    val nextHead = node.headMoves + if (move.from == opponent.head) 1 else 0
                    expanded += SearchNode(
                        Rules.apply(node.position, opponent, move),
                        rest,
                        nextHead,
                        node.path + move
                    )
                }
            }
            if (expanded.isEmpty()) return beam.map { it.position }
            beam = expanded
                .sortedByDescending { node ->
                    evaluate(node.position, opponent) +
                        if (adaptToObservedStyle) observedStyleBonus(node.position, opponent) else 0.0
                }
                .take(width)
        }
        return beam.map { it.position }
    }

    /**
     * Слабая поправка к прогнозу соперника по его привычкам в текущей партии.
     * Профиль влияет только на ранжирование ответов эксперта, а не на правила.
     */
    private fun observedStyleBonus(position: Position, side: Side): Double {
        val samples = opponentStyle.observedMoves
        if (samples < 4) return 0.0

        val buildRate = opponentStyle.pointBuildingMoves.toDouble() / samples
        val homeRate = opponentStyle.homeAdvances.toDouble() / samples
        var madePoints = 0
        var homeCheckers = 0
        for (progress in 0..23) {
            val count = maxOf(0, position.points[side.pointAt(progress)] * side.sign)
            if (count >= 2) madePoints++
            if (progress >= 18) homeCheckers += count
        }
        return madePoints * buildRate * 0.8 + homeCheckers * homeRate * 0.12
    }

    /** Очень простая оценка для новичка: движение с головы и создание собственного пункта. */
    private fun beginnerMoveScore(position: Position, side: Side, move: Move): Double {
        val next = Rules.apply(position, side, move)
        val releasedHead = if (move.from == side.head && move.to != -1) 2.0 else 0.0
        val builtPoint = if (move.to >= 0 && position.points[move.to] * side.sign == 1) 1.5 else 0.0
        val bearOff = if (move.to == -1) 5.0 else 0.0
        val remainingHead = maxOf(0, next.points[side.head] * side.sign)
        return releasedHead + builtPoint + bearOff - remainingHead * 0.08
    }

    /** Маленький тактический бонус: строить пункты, снимать шашки с головы и выносить. */
    private fun moveShapeBonus(
        before: Position,
        after: Position,
        side: Side,
        move: Move
    ): Double {
        val builtPoint = if (move.to >= 0 && before.points[move.to] * side.sign == 1) 2.4 else 0.0
        val releasedHead = if (move.from == side.head && move.to != -1) 1.2 else 0.0
        val bearOff = if (move.to == -1) 10.0 else 0.0
        val headReduction = maxOf(0, before.points[side.head] * side.sign) -
            maxOf(0, after.points[side.head] * side.sign)
        return builtPoint + releasedHead + bearOff + headReduction * 0.25
    }

    /** Небольшая надбавка за связные шашки и штраф за одиночные у блоков соперника. */
    private fun safetyBonus(position: Position, side: Side): Double {
        var bonus = 0.0
        for (progress in 0..23) {
            val point = side.pointAt(progress)
            val count = position.points[point] * side.sign
            if (count != 1) continue

            var nearestEnemyBlock = 7
            for (distance in 1..6) {
                val nextPoint = side.pointAt((progress + distance) % 24)
                if (position.points[nextPoint] * side.opponent().sign >= 2) {
                    nearestEnemyBlock = distance
                    break
                }
            }
            if (nearestEnemyBlock <= 6) bonus -= (7 - nearestEnemyBlock) * 0.7
        }
        return bonus
    }

    /** Позиционная оценка с точки зрения side; терминальная победа важнее любой эвристики. */
    private fun evaluate(position: Position, side: Side): Double {
        if (position.off(side) >= 15) return 1000000.0
        if (position.off(side.opponent()) >= 15) return -1000000.0
        return sideScore(position, side) - sideScore(position, side.opponent())
    }

    /**
     * Оценка учитывает не только продвижение, но и стратегическую структуру:
     * праймы, опорные пункты в дальней четверти, давление на шашки за блоком,
     * качество домашнего поля и эффективность выноса.
     */
    private fun sideScore(position: Position, side: Side): Double {
        var pip = 0.0
        var madePoints = 0
        var occupiedPoints = 0
        var excessStack = 0
        var homeCheckers = 0
        var homePoints = 0
        var madeHomePoints = 0
        var longestPrime = 0
        var currentPrime = 0
        var blockadePressure = 0.0
        var advancedAnchors = 0
        var furthestHomeProgress = -1
        var homeGaps = 0
        var excessHomeStack = 0

        for (progress in 0..23) {
            val point = side.pointAt(progress)
            val count = maxOf(0, position.points[point] * side.sign)

            if (count > 0) occupiedPoints++
            if (count >= 2) {
                madePoints++
                if (progress in 6..11) advancedAnchors++
                if (progress >= 18) madeHomePoints++
                currentPrime++
                longestPrime = maxOf(longestPrime, currentPrime)

                val enemyProgressAtPoint = side.opponent().progress(point)
                val enemyBehind = position.points.indices.sumOf { enemyPoint ->
                    if (side.opponent().progress(enemyPoint) < enemyProgressAtPoint)
                        maxOf(0, position.points[enemyPoint] * side.opponent().sign)
                    else 0
                }
                blockadePressure += enemyBehind * 0.55
            } else {
                currentPrime = 0
            }

            if (count == 1) currentPrime = 0
            if (count > 2) excessStack += count - 2
            if (count > 0) {
                pip += count * (24 - progress)
                if (progress >= 18) {
                    homeCheckers += count
                    homePoints++
                    furthestHomeProgress = maxOf(furthestHomeProgress, progress)
                    if (count > 3) excessHomeStack += count - 3
                }
            }
        }

        if (furthestHomeProgress >= 18) {
            for (progress in 18..furthestHomeProgress) {
                if (position.points[side.pointAt(progress)] * side.sign <= 0) homeGaps++
            }
        }

        val off = position.off(side)
        val remaining = 15 - off
        val allInHome = homeCheckers == remaining
        val headCount = maxOf(0, position.points[side.head] * side.sign)
        val bearOffBonus = if (allInHome) {
            off * 9.0 + homePoints * 1.1
        } else 0.0

        return -pip * 1.05 +
            off * 36.0 +
            madePoints * 6.2 +
            longestPrime * longestPrime * 1.9 +
            blockadePressure +
            advancedAnchors * 3.4 +
            occupiedPoints * 0.45 +
            homeCheckers * 1.35 +
            homePoints * 1.8 +
            madeHomePoints * 3.2 +
            bearOffBonus -
            homeGaps * if (allInHome) 2.0 else 0.8 -
            excessHomeStack * 1.25 -
            excessStack * 0.7 -
            headCount * 1.8
    }
}
