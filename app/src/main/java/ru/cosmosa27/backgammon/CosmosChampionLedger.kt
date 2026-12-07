package ru.cosmosa27.backgammon

/**
 * Durable championship history for Cosmos AI League.
 *
 * A title is counted only when a different model takes the crown.
 * If the current champion survives a checkpoint, that is counted as a
 * successful defence, not as another title. The inaugural champion receives
 * the first title. Store [serialize] beside model checkpoints and restore it
 * with [deserialize] when a league process resumes.
 *
 * This class is deliberately independent of Android and of model weights.
 */
internal class CosmosChampionLedger private constructor(
    private var gamesCompleted: Long,
    private var currentChampion: String,
    private val titleCounts: MutableMap<String, Int>,
    private val defenceCounts: MutableMap<String, Int>,
    private val history: MutableList<Event>
) {
    internal data class Event(
        val checkpoint: Int,
        val gamesCompleted: Long,
        val previousChampion: String?,
        val champion: String,
        val result: Result
    )

    internal enum class Result { INAUGURAL, NEW_CHAMPION, DEFENDED }

    internal data class ChampionCount(
        val model: String,
        val titles: Int,
        val successfulDefences: Int,
        val currentlyChampion: Boolean
    )

    val totalGames: Long get() = gamesCompleted
    val champion: String get() = currentChampion
    fun history(): List<Event> = history.toList()

    /** Record a checkpoint decision after the independent evaluation tournament. */
    fun recordCheckpoint(totalGames: Long, winner: String): Event {
        require(totalGames > gamesCompleted) { "Checkpoint game count must increase." }
        require(totalGames % CHECKPOINT_INTERVAL == 0L) {
            "Championship checkpoints must be recorded every $CHECKPOINT_INTERVAL games."
        }
        validateName(winner)

        val previous = currentChampion
        val result = if (winner == currentChampion) {
            defenceCounts[winner] = (defenceCounts[winner] ?: 0) + 1
            Result.DEFENDED
        } else {
            titleCounts[winner] = (titleCounts[winner] ?: 0) + 1
            currentChampion = winner
            Result.NEW_CHAMPION
        }

        gamesCompleted = totalGames
        val event = Event(
            checkpoint = history.size + 1,
            gamesCompleted = totalGames,
            previousChampion = previous,
            champion = winner,
            result = result
        )
        history += event
        return event
    }

    /** Number of times each model has actually taken the title. */
    fun counts(): List<ChampionCount> {
        val names = (titleCounts.keys + defenceCounts.keys + currentChampion).toSortedSet()
        return names.map { name ->
            ChampionCount(
                model = name,
                titles = titleCounts[name] ?: 0,
                successfulDefences = defenceCounts[name] ?: 0,
                currentlyChampion = name == currentChampion
            )
        }.sortedWith(compareByDescending<ChampionCount> { it.titles }
            .thenByDescending { it.successfulDefences }
            .thenBy { it.model })
    }

    /** Tab-separated, versioned format; no Android or third-party JSON dependency. */
    fun serialize(): String = buildString {
        appendLine(MAGIC)
        appendLine("games\t$gamesCompleted")
        appendLine("current\t$currentChampion")
        for ((name, count) in titleCounts.toSortedMap()) appendLine("titles\t$name\t$count")
        for ((name, count) in defenceCounts.toSortedMap()) appendLine("defences\t$name\t$count")
        for (event in history) {
            appendLine(
                listOf(
                    "event",
                    event.checkpoint,
                    event.gamesCompleted,
                    event.previousChampion ?: "-",
                    event.champion,
                    event.result.name
                ).joinToString("\t")
            )
        }
    }

    companion object {
        const val CHECKPOINT_INTERVAL = 1000L
        private const val MAGIC = "COSMOS_AI_CHAMPION_LEDGER_V1"

        fun start(initialChampion: String): CosmosChampionLedger {
            validateName(initialChampion)
            return CosmosChampionLedger(
                gamesCompleted = 0L,
                currentChampion = initialChampion,
                titleCounts = mutableMapOf(initialChampion to 1),
                defenceCounts = mutableMapOf(initialChampion to 0),
                history = mutableListOf(
                    Event(0, 0L, null, initialChampion, Result.INAUGURAL)
                )
            )
        }

        fun deserialize(snapshot: String): CosmosChampionLedger {
            val lines = snapshot.lineSequence().filter { it.isNotBlank() }.toList()
            require(lines.firstOrNull() == MAGIC) { "Unknown champion ledger format." }
            var games = 0L
            var current: String? = null
            val titles = mutableMapOf<String, Int>()
            val defences = mutableMapOf<String, Int>()
            val events = mutableListOf<Event>()

            for (line in lines.drop(1)) {
                val parts = line.split('\t')
                when (parts.firstOrNull()) {
                    "games" -> {
                        require(parts.size == 2)
                        games = parts[1].toLong()
                    }
                    "current" -> {
                        require(parts.size == 2)
                        current = parts[1].also(::validateName)
                    }
                    "titles", "defences" -> {
                        require(parts.size == 3)
                        validateName(parts[1])
                        val count = parts[2].toInt()
                        require(count >= 0)
                        if (parts[0] == "titles") titles[parts[1]] = count
                        else defences[parts[1]] = count
                    }
                    "event" -> {
                        require(parts.size == 6)
                        events += Event(
                            checkpoint = parts[1].toInt(),
                            gamesCompleted = parts[2].toLong(),
                            previousChampion = parts[3].takeUnless { it == "-" },
                            champion = parts[4].also(::validateName),
                            result = Result.valueOf(parts[5])
                        )
                    }
                    else -> error("Unknown champion ledger record: $line")
                }
            }

            val champion = current ?: error("Missing current champion.")
            require(games >= 0)
            require(events.isNotEmpty() && events.last().gamesCompleted == games) {
                "Champion ledger history does not match the saved game count."
            }
            require(titles.values.all { it >= 0 } && defences.values.all { it >= 0 })
            return CosmosChampionLedger(games, champion, titles, defences, events)
        }

        private fun validateName(name: String) {
            require(name.isNotBlank() && name.none { it == '\t' || it == '\n' || it == '\r' }) {
                "Model name must be non-empty and cannot contain tabs or newlines."
            }
        }
    }
}
