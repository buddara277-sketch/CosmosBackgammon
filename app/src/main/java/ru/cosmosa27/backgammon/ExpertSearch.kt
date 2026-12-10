package ru.cosmosa27.backgammon

/**
 * Поиск для экспертного уровня.
 *
 * Полные допустимые последовательности берутся из production Rules.
 * Поиск учитывает вероятности всех 21 броска костей и использует
 * итеративное углубление с ограничением ветвления по статической оценке.
 * Ограничение ветвления позволяет тратить вычисления на несколько сильных
 * продолжений, а не обрывать почти весь поиск из-за перебора слабых вариантов.
 */
internal data class ExpertCandidateScore(
    val path: List<Move>,
    val rawScore: Double,
    val searchedDepth: Int,
    val nodes: Int,
    val rootCandidatesConsidered: Int
)

internal data class ExpertAblationCandidate(
    val path: List<Move>,
    val baselineScore: Double,
    val strategicDelta: Double,
    val fullScore: Double
)

internal object ExpertSearch {
    private data class DiceRoll(val dice: List<Int>, val weight: Int)
    private data class Key(
        val points: List<Int>,
        val whiteOff: Int,
        val blackOff: Int,
        val side: Side,
        val perspective: Side,
        val turnsLeft: Int
    )
    private data class PositionKey(
        val points: List<Int>,
        val whiteOff: Int,
        val blackOff: Int
    )
    private data class RankedPath(val path: List<Move>, val position: Position, val score: Double)
    private data class Entry(val value: Double)

    private class SearchTimeout : RuntimeException()

    private val rolls: List<DiceRoll> = buildList {
        for (a in 1..6) for (b in a..6) {
            add(DiceRoll(if (a == b) listOf(a, a, a, a) else listOf(a, b), if (a == b) 1 else 2))
        }
    }

    // 120 ms is a bounded mobile budget; iterative deepening keeps a completed result.
    private const val THINK_TIME_NANOS = 120_000_000L
    private const val MAX_TURNS = 3
    private const val ROOT_BRANCHES = 18
    private const val SEARCH_BRANCHES = 8
    private const val TABLE_LIMIT = 60_000

    private var deadline = 0L
    private var nodes = 0
    private val table = LinkedHashMap<Key, Entry>(1024, 0.75f, true)

    fun chooseMove(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean,
        legalFirstMoves: List<Move>
    ): Move {
        if (legalFirstMoves.isEmpty()) return error("ExpertSearch requires a legal move")

        val rootPaths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            .filter { it.isNotEmpty() && it.first() in legalFirstMoves }
        val fullPaths = rankPaths(rootPaths, position, side, side, ROOT_BRANCHES)
            .map { it.path }
        if (fullPaths.isEmpty()) return legalFirstMoves.first()

        // Fallback is ready before deeper search starts.
        var bestPath = fullPaths.first()
        deadline = System.nanoTime() + THINK_TIME_NANOS
        nodes = 0
        table.clear()

        // Only a fully completed iteration can replace the current best path.
        for (depth in 1..MAX_TURNS) {
            var iterationBest: List<Move>? = null
            var iterationValue = Double.NEGATIVE_INFINITY
            try {
                for (path in fullPaths) {
                    checkTime()
                    val afterOwnTurn = applyPath(position, side, path)
                    val value = search(afterOwnTurn, side.opponent(), side, depth)
                    if (value > iterationValue) {
                        iterationValue = value
                        iterationBest = path
                    }
                }
                if (iterationBest != null) bestPath = iterationBest
            } catch (_: SearchTimeout) {
                break
            }
        }

        return bestPath.firstOrNull()?.takeIf { it in legalFirstMoves } ?: legalFirstMoves.first()
    }


    /**
     * Research API: scores the strongest distinct full-turn root candidates.
     * Uses the same evaluator, search, pruning and 120 ms budget as chooseMove().
     */
    fun analyzeCandidates(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean
    ): List<ExpertCandidateScore> {
        val rootPaths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            .filter { it.isNotEmpty() }
        val ranked = rankPaths(rootPaths, position, side, side, ROOT_BRANCHES)
        if (ranked.isEmpty()) return emptyList()

        deadline = System.nanoTime() + THINK_TIME_NANOS
        nodes = 0
        table.clear()

        var completedScores = ranked.associate { pathKey(it.path) to it.score }
        var completedDepth = 0
        for (depth in 1..MAX_TURNS) {
            val iterationScores = LinkedHashMap<String, Double>()
            try {
                for (candidate in ranked) {
                    checkTime()
                    iterationScores[pathKey(candidate.path)] =
                        search(candidate.position, side.opponent(), side, depth)
                }
                completedScores = iterationScores
                completedDepth = depth
            } catch (_: SearchTimeout) {
                break
            }
        }

        val nodeCount = nodes
        return ranked.mapNotNull { candidate ->
            completedScores[pathKey(candidate.path)]?.let { score ->
                ExpertCandidateScore(candidate.path, score, completedDepth, nodeCount, ranked.size)
            }
        }
    }

    private fun pathKey(path: List<Move>): String =
        path.joinToString(";") { "${it.from},${it.to},${it.die}" }

    private fun search(position: Position, side: Side, perspective: Side, turnsLeft: Int): Double {
        checkTime()
        if (position.off(perspective) >= 15) return 1_000_000.0
        if (position.off(perspective.opponent()) >= 15) return -1_000_000.0
        if (turnsLeft <= 0) return evaluate(position, perspective)

        val key = Key(position.points, position.whiteOff, position.blackOff, side, perspective, turnsLeft)
        table[key]?.let { return it.value }

        var expected = 0.0
        var totalWeight = 0
        for (roll in rolls) {
            checkTime()
            val rawPaths = Rules.legalMovePaths(position, side, roll.dice, 0, false)
                .filter { it.isNotEmpty() }
            val paths = rankPaths(rawPaths, position, side, perspective, SEARCH_BRANCHES)
            val outcome = if (paths.isEmpty()) {
                search(position, side.opponent(), perspective, turnsLeft - 1)
            } else {
                var best = if (side == perspective) Double.NEGATIVE_INFINITY else Double.POSITIVE_INFINITY
                for (candidate in paths) {
                    checkTime()
                    val value = search(candidate.position, side.opponent(), perspective, turnsLeft - 1)
                    if (side == perspective) {
                        if (value > best) best = value
                    } else if (value < best) {
                        best = value
                    }
                    if ((side == perspective && best >= 1_000_000.0) ||
                        (side != perspective && best <= -1_000_000.0)) break
                }
                best
            }
            expected += outcome * roll.weight
            totalWeight += roll.weight
        }

        val result = if (totalWeight == 0) evaluate(position, perspective)
            else expected / totalWeight
        if (table.size >= TABLE_LIMIT) {
            val iterator = table.entries.iterator()
            if (iterator.hasNext()) {
                iterator.next()
                iterator.remove()
            }
        }
        table[key] = Entry(result)
        return result
    }

    /**
     * Removes move-order duplicates that reach the same board, then keeps the
     * strongest candidates for the side to move. The opponent is ranked against
     * our perspective, so its most damaging replies are searched first.
     */
    private fun rankPaths(
        paths: List<List<Move>>,
        start: Position,
        side: Side,
        perspective: Side,
        limit: Int
    ): List<RankedPath> {
        val ranked = paths.map { path ->
            val next = applyPath(start, side, path)
            RankedPath(path, next, evaluate(next, perspective))
        }.distinctBy { candidate ->
            PositionKey(candidate.position.points, candidate.position.whiteOff, candidate.position.blackOff)
        }
        val ordered = if (side == perspective) {
            ranked.sortedByDescending { it.score }
        } else {
            ranked.sortedBy { it.score }
        }
        return ordered.take(limit)
    }

    private fun applyPath(start: Position, side: Side, path: List<Move>): Position {
        var result = start
        for (move in path) result = Rules.apply(result, side, move)
        return result
    }

    private fun checkTime() {
        nodes++
        if ((nodes and 31) == 0 && System.nanoTime() >= deadline) throw SearchTimeout()
    }

    /**
     * Controlled evaluator ablation for deterministic contract tests.
     * The baseline is the pre-v2 sideScore difference; the full evaluator adds
     * only the strategic feature layer, allowing its incremental effect to be measured.
     */
    internal fun evaluateForAblation(
        position: Position,
        perspective: Side,
        includeStrategicFeatures: Boolean
    ): Double {
        if (position.off(perspective) >= 15) return 1_000_000.0
        if (position.off(perspective.opponent()) >= 15) return -1_000_000.0
        val baseline = sideScore(position, perspective) - sideScore(position, perspective.opponent())
        return baseline + if (includeStrategicFeatures) {
            StrategicPositionFeatures.evaluation(position, perspective) * 8.0
        } else 0.0
    }

    /** Legacy evaluator's explicit prime-related terms, for ablation diagnostics. */
    internal fun baselinePrimeContribution(position: Position, perspective: Side): Double =
        baselinePrimeStructureScore(position, perspective) -
            baselinePrimeStructureScore(position, perspective.opponent())

    /** Isolated legacy longest-prime term, side-relative, for component overlap diagnostics. */
    internal fun baselineLongestPrimeContribution(position: Position, perspective: Side): Double =
        baselineLongestPrimeStructureScore(position, perspective) -
            baselineLongestPrimeStructureScore(position, perspective.opponent())

    /** Isolated legacy trapped-checker term, side-relative, for component overlap diagnostics. */
    internal fun baselineTrappedContribution(position: Position, perspective: Side): Double =
        baselineTrappedStructureScore(position, perspective) -
            baselineTrappedStructureScore(position, perspective.opponent())

    private fun baselineLongestPrimeStructureScore(position: Position, side: Side): Double {
        var run = 0
        var longest = 0
        for (progress in 0..23) {
            val count = maxOf(0, position.points[side.pointAt(progress)] * side.sign)
            run = if (count >= 2) run + 1 else 0
            longest = maxOf(longest, run)
        }
        return longest * longest * 1.7
    }

    private fun baselineTrappedStructureScore(position: Position, side: Side): Double {
        var trappedBehindPrime = 0
        val opponent = side.opponent()
        for (progress in 0..23) {
            val point = side.pointAt(progress)
            val count = maxOf(0, position.points[point] * side.sign)
            if (count >= 2) {
                val enemyBehind = (0..23).sumOf { enemyProgress ->
                    val enemyPoint = opponent.pointAt(enemyProgress)
                    if (enemyProgress < opponent.progress(point)) {
                        maxOf(0, position.points[enemyPoint] * opponent.sign)
                    } else 0
                }
                trappedBehindPrime += enemyBehind
            }
        }
        return trappedBehindPrime * 0.22
    }

    private fun baselinePrimeStructureScore(position: Position, side: Side): Double {
        var prime = 0
        var longestPrime = 0
        var primeValue = 0.0
        var trappedBehindPrime = 0
        val opponent = side.opponent()
        for (progress in 0..23) {
            val point = side.pointAt(progress)
            val count = maxOf(0, position.points[point] * side.sign)
            if (count >= 2) {
                prime++
                longestPrime = maxOf(longestPrime, prime)
                val enemyBehind = (0..23).sumOf { enemyProgress ->
                    val enemyPoint = opponent.pointAt(enemyProgress)
                    if (enemyProgress < opponent.progress(point)) {
                        maxOf(0, position.points[enemyPoint] * opponent.sign)
                    } else 0
                }
                trappedBehindPrime += enemyBehind
            } else {
                if (prime >= 2) primeValue += prime * prime * 1.25
                prime = 0
            }
        }
        if (prime >= 2) primeValue += prime * prime * 1.25
        return primeValue + longestPrime * longestPrime * 1.7 + trappedBehindPrime * 0.22
    }

    /**
     * Deterministic root-ranking comparison. Every item is a production-legal
     * full-turn path; scores differ only by the optional v2 strategic layer.
     * This intentionally excludes expectiminimax so ranking drift is isolated.
     */
    internal fun rankCandidatesForAblation(
        position: Position,
        side: Side,
        dice: List<Int>,
        headMoves: Int,
        allowTwoFromHead: Boolean
    ): List<ExpertAblationCandidate> {
        val paths = Rules.legalMovePaths(position, side, dice, headMoves, allowTwoFromHead)
            .filter { it.isNotEmpty() }
        return paths.map { path ->
            val next = applyPath(position, side, path)
            val baseline = evaluateForAblation(next, side, includeStrategicFeatures = false)
            val full = evaluateForAblation(next, side, includeStrategicFeatures = true)
            ExpertAblationCandidate(path, baseline, full - baseline, full)
        }.distinctBy { candidate ->
            val next = applyPath(position, side, candidate.path)
            PositionKey(next.points, next.whiteOff, next.blackOff)
        }
    }

    private fun evaluate(position: Position, perspective: Side): Double =
        evaluateForAblation(position, perspective, includeStrategicFeatures = true)

    /** Long-narde evaluation: race tempo, primes, advanced anchors and efficient bear-off. */
    private fun sideScore(position: Position, side: Side): Double {
        var pip = 0.0
        var made = 0
        var occupied = 0
        var prime = 0
        var longestPrime = 0
        var primeValue = 0.0
        var homeCheckers = 0
        var homePoints = 0
        var homeGaps = 0
        var advancedAnchors = 0
        var trappedBehindPrime = 0
        var isolated = 0
        var excessStack = 0
        var furthestHome = -1
        val opponent = side.opponent()

        for (progress in 0..23) {
            val point = side.pointAt(progress)
            val count = maxOf(0, position.points[point] * side.sign)
            if (count > 0) occupied++
            if (count >= 2) {
                made++
                prime++
                longestPrime = maxOf(longestPrime, prime)
                if (progress in 6..14) advancedAnchors++
                if (progress >= 18) homePoints++
                val enemyBehind = (0..23).sumOf { enemyProgress ->
                    val enemyPoint = opponent.pointAt(enemyProgress)
                    if (enemyProgress < opponent.progress(point)) {
                        maxOf(0, position.points[enemyPoint] * opponent.sign)
                    } else 0
                }
                trappedBehindPrime += enemyBehind
            } else {
                if (prime >= 2) primeValue += prime * prime * 1.25
                prime = 0
            }
            if (count == 1) isolated++
            if (count > 2) excessStack += count - 2
            if (count > 0) {
                pip += count * (24 - progress)
                if (progress >= 18) {
                    homeCheckers += count
                    furthestHome = maxOf(furthestHome, progress)
                }
            }
        }
        if (prime >= 2) primeValue += prime * prime * 1.25

        if (furthestHome >= 18) {
            for (p in 18..furthestHome) {
                if (position.points[side.pointAt(p)] * side.sign <= 0) homeGaps++
            }
        }

        val off = position.off(side)
        val remaining = 15 - off
        val allHome = homeCheckers == remaining
        val homeDistribution = if (allHome) {
            var spread = 0.0
            for (p in 18..23) {
                val n = maxOf(0, position.points[side.pointAt(p)] * side.sign)
                spread += minOf(n, 2) * 1.4 - maxOf(0, n - 3) * 1.1
            }
            spread
        } else 0.0

        val bearOff = if (allHome) off * 13.0 + homePoints * 2.0 else 0.0
        val headPenalty = maxOf(0, position.points[side.head] * side.sign) * 2.0

        return -pip * (if (allHome) 0.82 else 1.08) +
            off * 38.0 +
            made * 7.0 +
            occupied * 0.7 +
            primeValue +
            longestPrime * longestPrime * 1.7 +
            advancedAnchors * 4.0 +
            trappedBehindPrime * 0.22 +
            homeCheckers * 1.8 +
            homePoints * 2.6 +
            bearOff +
            homeDistribution -
            homeGaps * if (allHome) 2.6 else 0.65 -
            isolated * 0.35 -
            excessStack * 0.9 -
            headPenalty
    }
}
