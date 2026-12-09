package ru.cosmosa27.backgammon

/**
 * SuperBot — deterministic search bot for long backgammon.
 *
 * It does not use a neural model or a beam. Every root candidate is a complete
 * legal turn produced by Rules. For every future dice roll it enumerates every
 * complete legal reply, deduplicates only identical resulting positions, and
 * evaluates the resulting expectiminimax tree.
 */
internal object SuperBot {
    internal data class SearchStats(
        val rootPathCount: Int,
        val uniqueRootStates: Int,
        val completedDepth: Int,
        val nodes: Int,
        val elapsedMs: Long,
        val timedOut: Boolean,
        val transpositionHits: Int,
        val cachedStates: Int,
        val chanceOutcomes: Int,
        val replyPaths: Int
    )

    private data class DiceRoll(val dice: List<Int>, val weight: Int)

    private data class Key(
        val points: List<Int>,
        val whiteOff: Int,
        val blackOff: Int,
        val side: Side,
        val turnsLeft: Int
    )

    private class SearchTimeout : RuntimeException()

    private class Context(
        private val perspective: Side,
        private val deadline: Long
    ) {
        var nodes: Int = 0
            private set
        var transpositionHits: Int = 0
            private set
        var chanceOutcomes: Int = 0
            private set
        var replyPaths: Int = 0
            private set
        val cachedStates: Int get() = table.size
        private val table = HashMap<Key, Double>(16_384)

        fun search(position: Position, side: Side, turnsLeft: Int): Double {
            tick()
            if (position.off(perspective) >= 15) return terminalScore(position, perspective)
            if (position.off(perspective.opponent()) >= 15) return terminalScore(position, perspective)
            if (turnsLeft <= 0) return evaluate(position, perspective)

            val key = Key(position.points, position.whiteOff, position.blackOff, side, turnsLeft)
            table[key]?.let {
                transpositionHits++
                return it
            }

            var weightedValue = 0.0
            var totalWeight = 0
            for (roll in ROLLS) {
                tick()
                chanceOutcomes++
                val paths = Rules.legalMovePaths(position, side, roll.dice, 0, false)
                replyPaths += paths.size
                val value = if (paths.isEmpty()) {
                    search(position, side.opponent(), turnsLeft - 1)
                } else {
                    val nextPositions = paths.asSequence()
                        .filter { it.isNotEmpty() }
                        .map { applyPath(position, side, it) }
                        .distinct()
                        .toList()
                    val ordered = if (side == perspective) {
                        nextPositions.sortedByDescending { evaluate(it, perspective) }
                    } else {
                        nextPositions.sortedBy { evaluate(it, perspective) }
                    }
                    var best = if (side == perspective) Double.NEGATIVE_INFINITY
                        else Double.POSITIVE_INFINITY
                    for (next in ordered) {
                        val candidate = search(next, side.opponent(), turnsLeft - 1)
                        if (side == perspective) {
                            if (candidate > best) best = candidate
                            if (best >= MAX_TERMINAL_SCORE) break
                        } else {
                            if (candidate < best) best = candidate
                            if (best <= -MAX_TERMINAL_SCORE) break
                        }
                    }
                    best
                }
                weightedValue += value * roll.weight
                totalWeight += roll.weight
            }

            val result = if (totalWeight == 0) evaluate(position, perspective)
                else weightedValue / totalWeight
            table[key] = result
            return result
        }

        private fun tick() {
            nodes++
            if ((nodes and 15) == 0 && System.nanoTime() >= deadline) throw SearchTimeout()
        }
    }

    private val ROLLS: List<DiceRoll> = buildList {
        for (a in 1..6) for (b in a..6) {
            add(DiceRoll(if (a == b) listOf(a, a, a, a) else listOf(a, b), if (a == b) 1 else 2))
        }
    }

    private const val WIN_SCORE = 1_000_000.0
    private const val MAX_TERMINAL_SCORE = WIN_SCORE + 40_000.0
    private const val THINK_BUDGET_NANOS = 120_000_000L
    private const val MAX_DEPTH = 3

    @Volatile
    var lastStats: SearchStats = SearchStats(0, 0, 0, 0, 0, false, 0, 0, 0, 0)
        private set

    fun chooseMove(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        legalFirstMoves: List<Move>
    ): Move {
        require(legalFirstMoves.isNotEmpty())
        val started = System.nanoTime()
        val fullPaths = Rules.legalMovePaths(
            position, side, dice, headMoves, allowTwoFromHead
        ).filter { path -> path.isNotEmpty() && path.first() in legalFirstMoves }

        if (fullPaths.isEmpty()) {
            lastStats = SearchStats(0, 0, 0, 0, elapsedMs(started), false, 0, 0, 0, 0)
            return legalFirstMoves.first()
        }

        // Different move orders can reach the same board. They are strategically
        // equivalent after the turn, so search that resulting state only once.
        val rootCandidates = fullPaths
            .distinctBy { applyPath(position, side, it) }
            .sortedByDescending { evaluate(applyPath(position, side, it), side) }

        var bestPath = rootCandidates.first()
        var completedDepth = 0
        var timedOut = false
        val deadline = started + THINK_BUDGET_NANOS
        // Reuse exact transpositions across iterative-deepening passes.
        // The table key includes turnsLeft, so values from shallower depths
        // cannot be mistaken for values from deeper searches.
        val context = Context(side, deadline)

        for (depth in 1..MAX_DEPTH) {
            var iterationBest: List<Move>? = null
            var iterationValue = Double.NEGATIVE_INFINITY
            try {
                for (path in rootCandidates) {
                    if (System.nanoTime() >= deadline) throw SearchTimeout()
                    val afterTurn = applyPath(position, side, path)
                    val value = context.search(afterTurn, side.opponent(), depth)
                    if (value > iterationValue) {
                        iterationValue = value
                        iterationBest = path
                    }
                    if (iterationValue >= WIN_SCORE) break
                }
                if (iterationBest != null) {
                    bestPath = iterationBest
                    completedDepth = depth
                }
            } catch (_: SearchTimeout) {
                timedOut = true
                break
            }
        }

        lastStats = SearchStats(
            rootPathCount = fullPaths.size,
            uniqueRootStates = rootCandidates.size,
            completedDepth = completedDepth,
            nodes = context.nodes,
            elapsedMs = elapsedMs(started),
            timedOut = timedOut,
            transpositionHits = context.transpositionHits,
            cachedStates = context.cachedStates,
            chanceOutcomes = context.chanceOutcomes,
            replyPaths = context.replyPaths
        )
        return bestPath.first().takeIf { it in legalFirstMoves } ?: legalFirstMoves.first()
    }

    private fun elapsedMs(started: Long): Long =
        (System.nanoTime() - started).coerceAtLeast(0L) / 1_000_000L

    private fun applyPath(start: Position, side: Side, path: List<Move>): Position {
        var position = start
        for (move in path) position = Rules.apply(position, side, move)
        return position
    }

    private fun terminalScore(position: Position, perspective: Side): Double {
        val loser = if (position.off(perspective) >= 15) perspective.opponent() else perspective
        val points = Rules.classifyResult(position, loser).points
        val magnitude = WIN_SCORE + points * 10_000.0
        return if (loser == perspective) -magnitude else magnitude
    }

    private fun evaluate(position: Position, perspective: Side): Double {
        if (position.off(perspective) >= 15 || position.off(perspective.opponent()) >= 15) {
            return terminalScore(position, perspective)
        }
        return sideScore(position, perspective) - sideScore(position, perspective.opponent())
    }

    /** Test seam for deterministic tactical-evaluation regression tests. */
    internal fun evaluatePosition(position: Position, perspective: Side): Double =
        evaluate(position, perspective)

    internal fun sideScoreForTesting(position: Position, side: Side): Double =
        sideScore(position, side)

    internal fun coxThreatForTesting(position: Position, side: Side): Double =
        coxThreat(position, side)

    private fun coxThreat(position: Position, side: Side): Double {
        if (position.off(side) > 0) return 0.0
        val startingQuarter = (0..5).sumOf { progress ->
            maxOf(0, position.points[side.pointAt(progress)] * side.sign)
        }
        val opponent = side.opponent()
        val opponentHome = (18..23).sumOf { progress ->
            maxOf(0, position.points[opponent.pointAt(progress)] * opponent.sign)
        }
        val homePressure = (opponentHome / 15.0).coerceIn(0.0, 1.0)
        return startingQuarter * homePressure * (1.0 + position.off(opponent) * 0.18)
    }

    /**
     * Symmetric long-backgammon evaluator: race tempo, made points, prime length,
     * blockade pressure, advanced anchors, home-board quality, bear-off progress,
     * checker distribution and release of the starting head.
     */
    private fun sideScore(position: Position, side: Side): Double {
        var pipCount = 0.0
        var madePoints = 0
        var occupiedPoints = 0
        var isolatedCheckers = 0
        var excessStack = 0
        var longestPrime = 0
        var currentPrime = 0
        var primeStructure = 0.0
        var blockadePressure = 0.0
        var advancedAnchors = 0
        var homeCheckers = 0
        var homeMadePoints = 0
        var homeOccupiedPoints = 0
        var startingQuarterCheckers = 0
        var middleFieldMadePoints = 0
        var homeGaps = 0
        var furthestHome = -1
        val opponent = side.opponent()

        for (progress in 0..23) {
            val point = side.pointAt(progress)
            val count = maxOf(0, position.points[point] * side.sign)
            if (count > 0) occupiedPoints++
            if (count == 1) isolatedCheckers++
            if (count > 2) excessStack += count - 2

            if (count >= 2) {
                madePoints++
                currentPrime++
                longestPrime = maxOf(longestPrime, currentPrime)
                if (progress in 6..17) advancedAnchors++
                if (progress in 8..17) middleFieldMadePoints++
                if (progress >= 18) {
                    homeMadePoints++
                    homeOccupiedPoints++
                }

                val opponentProgressAtPoint = opponent.progress(point)
                val trapped = (0..23).sumOf { enemyProgress ->
                    val enemyPoint = opponent.pointAt(enemyProgress)
                    if (enemyProgress < opponentProgressAtPoint)
                        maxOf(0, position.points[enemyPoint] * opponent.sign)
                    else 0
                }
                blockadePressure += trapped * 0.38
            } else {
                if (currentPrime >= 2) primeStructure += currentPrime * currentPrime * 1.45
                currentPrime = 0
            }

            if (progress in 0..5) startingQuarterCheckers += count

            if (count > 0) {
                pipCount += count * (24 - progress)
                if (progress >= 18) {
                    homeCheckers += count
                    furthestHome = maxOf(furthestHome, progress)
                }
            }
        }
        if (currentPrime >= 2) primeStructure += currentPrime * currentPrime * 1.45

        if (furthestHome >= 18) {
            for (progress in 18..furthestHome) {
                if (position.points[side.pointAt(progress)] * side.sign <= 0) homeGaps++
            }
        }

        val off = position.off(side)
        val remaining = 15 - off
        val coxThreat = coxThreat(position, side)
        val allHome = homeCheckers == remaining
        val headCount = maxOf(0, position.points[side.head] * side.sign)
        val homeDistribution = if (allHome) {
            var value = 0.0
            for (progress in 18..23) {
                val count = maxOf(0, position.points[side.pointAt(progress)] * side.sign)
                value += minOf(count, 2) * 1.6 - maxOf(0, count - 3) * 1.25
            }
            value
        } else 0.0

        val bearOffValue = if (allHome) off * 15.0 + homeMadePoints * 2.8 + homeDistribution else 0.0
        val raceFactor = if (allHome) 0.84 else 1.08

        return -pipCount * raceFactor +
            off * 42.0 +
            madePoints * 8.5 +
            occupiedPoints * 1.8 +
            primeStructure +
            longestPrime * longestPrime * 2.2 +
            blockadePressure +
            advancedAnchors * 5.8 +
            middleFieldMadePoints * 2.4 +
            homeCheckers * 2.2 +
            homeMadePoints * 8.0 +
            homeOccupiedPoints * 1.6 +
            bearOffValue -
            homeGaps * if (allHome) 2.8 else 0.7 -
            isolatedCheckers * 0.55 -
            excessStack * 1.35 -
            headCount * 2.4 -
            coxThreat * 22.0
    }
}
