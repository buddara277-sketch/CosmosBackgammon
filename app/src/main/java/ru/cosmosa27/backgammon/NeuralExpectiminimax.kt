package ru.cosmosa27.backgammon

/**
 * Полный expectiminimax для экспериментального оценщика.
 *
 * На каждом будущем ходе перебираются все 21 неупорядоченный исход костей
 * с правильными вероятностями (сумма весов = 36), затем все допустимые
 * полные последовательности Rules. Никаких собственных правил перемещения.
 *
 * depth = 1 оценивает позицию после текущего полного хода.
 * depth = 2 дополнительно просматривает один полный ответ соперника
 * по всем 21 броскам. Более глубокие уровни намеренно не включены
 * до замеров скорости и качества на турнире.
 */
internal object NeuralExpectiminimax {
    internal data class DiceOutcome(val dice: List<Int>, val weight: Int)

    internal val allDiceOutcomes: List<DiceOutcome> = buildList {
        for (a in 1..6) {
            for (b in a..6) {
                add(
                    DiceOutcome(
                        dice = if (a == b) listOf(a, a, a, a) else listOf(a, b),
                        weight = if (a == b) 1 else 2
                    )
                )
            }
        }
    }

    internal data class DecisionDiagnostics(val decisions: Long, val nearTies: Long) {
        val nearTieRate: Double get() = if (decisions == 0L) 0.0 else nearTies.toDouble() / decisions
    }
    private var diagnosticDecisions = 0L
    private var diagnosticNearTies = 0L
    internal fun resetDiagnostics() { diagnosticDecisions = 0L; diagnosticNearTies = 0L }
    internal fun diagnostics() = DecisionDiagnostics(diagnosticDecisions, diagnosticNearTies)

    private data class Key(
        val points: List<Int>,
        val whiteOff: Int,
        val blackOff: Int,
        val side: Side,
        val perspective: Side,
        val turnsLeft: Int
    )

    fun chooseMove(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        legalFirstMoves: List<Move>,
        evaluator: PositionValueEvaluator,
        depth: Int = 2
    ): Move {
        require(legalFirstMoves.isNotEmpty())
        require(depth >= 1)

        val paths = Rules.legalMovePaths(
            position, side, dice, headMoves, allowTwoFromHead
        ).filter { path -> path.isNotEmpty() && path.first() in legalFirstMoves }
        if (paths.isEmpty()) return legalFirstMoves.first()

        val memo = HashMap<Key, Double>()
        var bestPath = paths.first()
        var bestValue = Double.NEGATIVE_INFINITY
        var secondBestValue = Double.NEGATIVE_INFINITY

        for (path in paths) {
            val next = applyPath(position, side, path)
            val value = if (next.off(side) >= 15) 1.0 else
                expect(next, side.opponent(), side, depth - 1, evaluator, memo)
            if (value > bestValue) {
                secondBestValue = bestValue
                bestValue = value
                bestPath = path
            } else if (value > secondBestValue) {
                secondBestValue = value
            }
        }
        if (paths.size >= 2) {
            diagnosticDecisions++
            if (bestValue - secondBestValue < 1e-4) diagnosticNearTies++
        }
        return bestPath.first().takeIf { it in legalFirstMoves } ?: legalFirstMoves.first()
    }

    private fun expect(
        position: Position,
        side: Side,
        perspective: Side,
        turnsLeft: Int,
        evaluator: PositionValueEvaluator,
        memo: MutableMap<Key, Double>
    ): Double {
        if (position.off(perspective) >= 15) return 1.0
        if (position.off(perspective.opponent()) >= 15) return -1.0
        if (turnsLeft <= 0) return evaluator.value(position, perspective)

        val key = Key(
            position.points, position.whiteOff, position.blackOff,
            side, perspective, turnsLeft
        )
        memo[key]?.let { return it }

        var weighted = 0.0
        var totalWeight = 0
        for (outcome in allDiceOutcomes) {
            val paths = Rules.legalMovePaths(position, side, outcome.dice, 0, false)
            val outcomeValue = if (paths.isEmpty()) {
                expect(position, side.opponent(), perspective, turnsLeft - 1, evaluator, memo)
            } else {
                var best = if (side == perspective) Double.NEGATIVE_INFINITY
                    else Double.POSITIVE_INFINITY
                for (path in paths) {
                    val next = applyPath(position, side, path)
                    val value = if (next.off(perspective) >= 15) 1.0
                        else if (next.off(perspective.opponent()) >= 15) -1.0
                        else expect(
                            next, side.opponent(), perspective, turnsLeft - 1,
                            evaluator, memo
                        )
                    if (side == perspective) {
                        if (value > best) best = value
                    } else if (value < best) {
                        best = value
                    }
                    if ((side == perspective && best >= 1.0) ||
                        (side != perspective && best <= -1.0)
                    ) break
                }
                best
            }
            weighted += outcomeValue * outcome.weight
            totalWeight += outcome.weight
        }

        val result = if (totalWeight == 0) evaluator.value(position, perspective)
            else weighted / totalWeight
        memo[key] = result
        return result
    }

    private fun applyPath(start: Position, side: Side, path: List<Move>): Position {
        var current = start
        for (move in path) current = Rules.apply(current, side, move)
        return current
    }
    /**
     * Research-only root reranking: Alice's expectiminimax remains the value
     * baseline; Mega Teacher contributes a small standardized state-action
     * preference. Rules.kt supplies every full legal candidate path.
     *
     * A zero teacherWeight is an exact Alice-only ablation. This method does
     * not alter chooseMove(), Alice weights, or production bot behavior.
     */
    fun chooseMoveWithTeacher(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        legalFirstMoves: List<Move>,
        evaluator: PositionValueEvaluator,
        teacher: MegaTeacherActionRanker,
        teacherWeight: Double = 0.10,
        depth: Int = 1
    ): Move {
        require(legalFirstMoves.isNotEmpty())
        require(teacherWeight in 0.0..1.0)
        require(depth >= 1)
        val paths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            .filter { it.isNotEmpty() && it.first() in legalFirstMoves }
        if (paths.isEmpty()) return legalFirstMoves.first()

        val memo = HashMap<Key, Double>()
        val rows = paths.map { path ->
            val next = applyPath(position, side, path)
            val aliceValue = if (next.off(side) >= 15) 1.0
                else expect(next, side.opponent(), side, depth - 1, evaluator, memo)
            val teacherValue = teacher.scoreCandidate(
                position, side, dice, headMoves, allowTwoFromHead, path
            )
            Triple(path, aliceValue, teacherValue)
        }
        val mean = rows.map { it.third }.average()
        val variance = rows.map { (it.third - mean) * (it.third - mean) }.average()
        val deviation = kotlin.math.sqrt(variance)
        return rows.maxBy { row ->
            val standardized = if (deviation <= 1e-12) 0.0 else (row.third - mean) / deviation
            row.second + teacherWeight * kotlin.math.tanh(standardized)
        }.first.first()
    }

}
