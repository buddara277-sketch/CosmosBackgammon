package ru.cosmosa27.backgammon

/**
 * Title ledger for the agreed five-player championship:
 * four challengers x ten games = 40 games per round; 30 rounds = 1,200 games.
 */
internal class CosmosChampionshipLedger private constructor(
    private var gamesCompleted: Long,
    private var currentChampion: String,
    private val stats: MutableMap<String, MutableStats>,
    private val events: MutableList<Event>
) {
    private data class MutableStats(
        var titles: Int = 0,
        var successfulDefences: Int = 0,
        var gamesHeld: Long = 0,
        var longestReign: Long = 0,
        var currentReign: Long = 0
    )

    data class Event(
        val round: Int,
        val gamesCompleted: Long,
        val gamesInRound: Int,
        val previousChampion: String?,
        val champion: String,
        val result: Result,
        val previousChampionReignGames: Long,
        val newChampionCurrentReignGames: Long
    )

    enum class Result { INAUGURAL, NEW_CHAMPION, DEFENDED }

    data class ChampionCount(
        val model: String,
        val titles: Int,
        val successfulDefences: Int,
        val gamesHeldAsChampion: Long,
        val longestReignGames: Long,
        val currentReignGames: Long,
        val currentlyChampion: Boolean
    )

    val totalGames: Long get() = gamesCompleted
    val champion: String get() = currentChampion
    fun history(): List<Event> = events.toList()

    /** Incumbent accrues this round's 40 games before the judge records the decision. */
    fun recordRound(totalGames: Long, gamesInRound: Int, winner: String): Event {
        require(gamesInRound == GAMES_PER_ROUND) {
            "Each round must contain exactly $GAMES_PER_ROUND games."
        }
        require(totalGames == gamesCompleted + gamesInRound) {
            "Round must advance the cumulative count by exactly $gamesInRound games."
        }
        require(totalGames <= TOTAL_GAMES) {
            "Championship cannot exceed $TOTAL_GAMES games."
        }
        require(totalGames % GAMES_PER_ROUND == 0L)
        require(winner in CONTESTANTS) { "Unknown championship participant: $winner" }

        val previous = currentChampion
        val incumbentStats = stats.getValue(previous)
        incumbentStats.currentReign += gamesInRound
        incumbentStats.gamesHeld += gamesInRound
        incumbentStats.longestReign = maxOf(
            incumbentStats.longestReign, incumbentStats.currentReign
        )
        val previousReignAfterRound = incumbentStats.currentReign

        val result = if (winner == previous) {
            incumbentStats.successfulDefences++
            Result.DEFENDED
        } else {
            incumbentStats.currentReign = 0
            stats.getValue(winner).titles++
            currentChampion = winner
            Result.NEW_CHAMPION
        }

        gamesCompleted = totalGames
        val event = Event(
            round = events.size,
            gamesCompleted = totalGames,
            gamesInRound = gamesInRound,
            previousChampion = previous,
            champion = winner,
            result = result,
            previousChampionReignGames = previousReignAfterRound,
            newChampionCurrentReignGames = stats.getValue(currentChampion).currentReign
        )
        events += event
        return event
    }

    fun counts(): List<ChampionCount> = stats.map { (name, value) ->
        ChampionCount(
            model = name,
            titles = value.titles,
            successfulDefences = value.successfulDefences,
            gamesHeldAsChampion = value.gamesHeld,
            longestReignGames = value.longestReign,
            currentReignGames = value.currentReign,
            currentlyChampion = name == currentChampion
        )
    }.sortedWith(
        compareByDescending<ChampionCount> { it.titles }
            .thenByDescending { it.gamesHeldAsChampion }
            .thenBy { it.model }
    )

    fun asText(): String = buildString {
        appendLine("COSMOS_AI_CHAMPIONSHIP_LEDGER_V2")
        appendLine("totalGames=$gamesCompleted")
        appendLine("currentChampion=$currentChampion")
        appendLine("rounds=${events.size - 1}")
        appendLine("gamesPerRound=$GAMES_PER_ROUND")
        appendLine("totalRounds=$TOTAL_ROUNDS")
        appendLine()
        appendLine("CHAMPION_SUMMARY")
        for (row in counts()) {
            appendLine(listOf(
                row.model,
                "titles=${row.titles}",
                "defences=${row.successfulDefences}",
                "gamesHeld=${row.gamesHeldAsChampion}",
                "longestReign=${row.longestReignGames}",
                "currentReign=${row.currentReignGames}",
                "current=${row.currentlyChampion}"
            ).joinToString("\t"))
        }
        appendLine()
        appendLine("ROUND_HISTORY")
        for (event in events) {
            appendLine(listOf(
                event.round, event.gamesCompleted, event.gamesInRound,
                event.previousChampion ?: "-", event.champion, event.result.name,
                event.previousChampionReignGames, event.newChampionCurrentReignGames
            ).joinToString("\t"))
        }
    }

    companion object {
        val CONTESTANTS = linkedSetOf(
            "Bot5 Pro", "Orion128", "Alice-Train", "Nova64", "Aika256"
        )
        const val GAMES_PER_MATCHUP = 10
        const val CHALLENGERS_PER_ROUND = 4
        const val GAMES_PER_ROUND = GAMES_PER_MATCHUP * CHALLENGERS_PER_ROUND
        const val TOTAL_ROUNDS = 30
        const val TOTAL_GAMES = GAMES_PER_ROUND.toLong() * TOTAL_ROUNDS

        fun start(initialChampion: String = "Bot5 Pro"): CosmosChampionshipLedger {
            require(initialChampion in CONTESTANTS) {
                "Initial champion must be one of the five championship participants."
            }
            val stats = CONTESTANTS.associateWith { name ->
                MutableStats(titles = if (name == initialChampion) 1 else 0)
            }.toMutableMap()
            return CosmosChampionshipLedger(
                gamesCompleted = 0L,
                currentChampion = initialChampion,
                stats = stats,
                events = mutableListOf(
                    Event(0, 0L, 0, null, initialChampion, Result.INAUGURAL, 0L, 0L)
                )
            )
        }
    }
}
