package ru.cosmosa27.backgammon

import kotlin.random.Random

/** Игровой фасад для интерфейса. Все проверки ходов выполняет чистый Rules.kt. */
/**
 * Один общий Random.Default для обычной игры. Не создаём Random на каждом броске:
 * тесты могут передать отдельный seeded Random для воспроизводимой статистики.
 */
internal object DiceRoller {
    fun roll(random: Random = Random.Default): Pair<Int, Int> =
        random.nextInt(1, 7) to random.nextInt(1, 7)
}

class GameEngine(
    private val diceSource: () -> Pair<Int, Int> = { DiceRoller.roll() }
) {
    private data class PlayerMoveUndoSnapshot(
        val position: Position,
        val turnPaths: List<List<Move>>,
        val dice: List<Int>,
        val lastRolledDice: List<Int>,
        val usedDice: List<Int>,
        val whiteTurn: Boolean,
        val gameOver: Boolean,
        val result: GameResult?,
        val lastMessage: String,
        val headMoves: Int,
        val isDoubleRoll: Boolean,
        val allowTwoFromHead: Boolean,
        val secondPlayerFirstTurnPending: Boolean,
        val awaitingOpeningRoll: Boolean,
        val observations: List<Pair<Position, Move>> = emptyList()
    )

    /** Внутренний конструктор для проверки реальных игровых ситуаций на заданной позиции. */
    internal constructor(initialPosition: Position, diceSource: () -> Pair<Int, Int>) : this(diceSource) {
        position = initialPosition
        awaitingOpeningRoll = false
    }

    init {
        Bot.resetOpponentStyle()
    }

    private var position = Position.initial()
    // Полный допустимый план текущего броска. После каждого шага оставляем
    // только продолжения, в которых этот шаг был первым (модель эталонного движка).
    private var turnPaths: List<List<Move>> = emptyList()
    val points: IntArray get() = position.points.toIntArray()
    val whiteBarredOff: Int get() = position.whiteOff
    val blackBarredOff: Int get() = position.blackOff
    var dice = mutableListOf<Int>()
        private set
    var lastRolledDice: List<Int> = emptyList()
        private set
    var usedDice = mutableListOf<Int>()
        private set
    var whiteTurn = true
        private set
    var gameOver = false
        private set
    var result: GameResult? = null
        private set
    var lastMessage = "Бросьте кубики"
        private set
    var difficulty = 3
    /** Нормальные броски ходов; стартовый определяющий бросок сюда не входит. */
    var turnRollCount: Int = 0
        private set
    var doubleRollCount: Int = 0
        private set
    private var headMoves = 0
    private var isDoubleRoll = false
    private var allowTwoFromHead = false
    private var secondPlayerFirstTurnPending = false
    var awaitingOpeningRoll = true
        private set
    private var firstPlayerMoveSnapshot: PlayerMoveUndoSnapshot? = null
    private var playerMoveActionsThisTurn = 0
    val canUndoFirstMove: Boolean get() = firstPlayerMoveSnapshot != null

    fun reset() {
        Bot.resetOpponentStyle()
        position = Position.initial()
        turnPaths = emptyList()
        dice.clear()
        lastRolledDice = emptyList()
        usedDice.clear()
        whiteTurn = true
        gameOver = false
        result = null
        headMoves = 0
        turnRollCount = 0
        doubleRollCount = 0
        isDoubleRoll = false
        allowTwoFromHead = false
        secondPlayerFirstTurnPending = false
        awaitingOpeningRoll = true
        firstPlayerMoveSnapshot = null
        playerMoveActionsThisTurn = 0
        lastMessage = "Нажмите на кубики для первого броска"
    }

    fun openingRoll() {
        if (gameOver || dice.isNotEmpty() || !awaitingOpeningRoll) return
        firstPlayerMoveSnapshot = null
        playerMoveActionsThisTurn = 0
        awaitingOpeningRoll = false
        var opening: Pair<Int, Int>
        do {
            opening = diceSource()
        } while (opening.first == opening.second)
        val (white, black) = opening
        whiteTurn = white > black
        isDoubleRoll = false
        allowTwoFromHead = false
        secondPlayerFirstTurnPending = true
        dice = mutableListOf(white, black)
        lastRolledDice = dice.toList()
        usedDice.clear()
        lastMessage = if (whiteTurn) "Первый ход за вами: $white против $black"
            else "Бот начинает: $black против $white"
        refreshTurnPaths()
    }

    fun roll() {
        if (gameOver || dice.isNotEmpty()) return
        if (whiteTurn) {
            firstPlayerMoveSnapshot = null
            playerMoveActionsThisTurn = 0
        }
        val (a, b) = diceSource()
        turnRollCount++
        isDoubleRoll = a == b
        if (isDoubleRoll) doubleRollCount++
        allowTwoFromHead = secondPlayerFirstTurnPending &&
            isDoubleRoll && a in setOf(3, 4, 6)
        secondPlayerFirstTurnPending = false
        dice = if (isDoubleRoll) mutableListOf(a, a, a, a) else mutableListOf(a, b)
        lastRolledDice = dice.toList()
        usedDice.clear()
        lastMessage = "Кубики: $a и $b"
        refreshTurnPaths()
        if (legalMoves().isEmpty()) endTurn()
    }

    private fun refreshTurnPaths() {
        turnPaths = if (dice.isEmpty()) emptyList() else Rules.legalMovePaths(
            position, if (whiteTurn) Side.WHITE else Side.BLACK, dice, headMoves, allowTwoFromHead
        )
    }

    /** Первые шаги заранее рассчитанных полных вариантов броска. */
    fun legalMoves(): List<Move> = turnPaths.mapNotNull { it.firstOrNull() }.distinct()

    fun legalMovePath(from: Int, to: Int): List<Move> {
        val paths = turnPaths

        // Выброс — самостоятельный выбор наравне с ходом внутри дома.
        // Не ищем его как продолжение маршрута: берём непосредственный
        // первый шаг полного допустимого варианта броска.
        if (to == -1) {
            return paths.mapNotNull { it.firstOrNull() }
                .firstOrNull { it.from == from && it.to == -1 }
                ?.let { listOf(it) }
                .orEmpty()
        }

        // Сначала открываем прямой первый шаг любого допустимого полного
        // варианта броска. Это важно: ход этой шашкой и выброс другой шашкой
        // могут быть равноправными альтернативами в одном броске.
        val immediate = paths.mapNotNull { it.firstOrNull() }
            .firstOrNull { it.from == from && it.to == to }
        if (immediate != null) return listOf(immediate)

        // Для обычного перемещения сохраняем возможность пройти одной шашкой
        // несколько костей подряд, если такой маршрут разрешён правилами.
        return Rules.checkerPrefixes(paths, from)
            .filter { it.lastOrNull()?.to == to }
            .maxByOrNull { it.size }
            .orEmpty()
    }

    fun legalDestinations(from: Int): List<Int> {
        val paths = turnPaths
        // Включаем самостоятельные первые действия (в том числе выброс в -1),
        // а также более длинные непрерывные маршруты этой же шашки.
        val immediate = paths.mapNotNull { it.firstOrNull() }
            .filter { it.from == from }
            .map { it.to }
        val continuations = Rules.checkerPrefixes(paths, from)
            .mapNotNull { it.lastOrNull()?.to }
        return (immediate + continuations).distinct()
    }

    /** Обычный ход одной костью — используется ботом и пошаговыми сценариями. */
    fun move(from: Int, to: Int): Boolean {
        if (gameOver) return false
        val step = legalMoves().firstOrNull { it.from == from && it.to == to } ?: return false
        val isPlayerMove = whiteTurn
        val undoSnapshot = if (isPlayerMove) captureFirstPlayerMoveSnapshot() else null
        val observations = mutableListOf<Pair<Position, Move>>()
        if (isPlayerMove) {
            val before = position
            Bot.observeOpponentMove(before, Side.WHITE, step)
            observations += before to step
        }
        apply(step)
        if (isPlayerMove) commitPlayerMoveAction(undoSnapshot, observations)
        return completeMoveIfNeeded()
    }

    /** Одно касание перемещает одну шашку; сумма костей доступна только для её непрерывного маршрута. */
    fun moveTo(from: Int, to: Int): Boolean {
        if (gameOver) return false
        val path = legalMovePath(from, to)
        if (path.isEmpty()) return false
        val isPlayerMove = whiteTurn
        val undoSnapshot = if (isPlayerMove) captureFirstPlayerMoveSnapshot() else null
        val observations = mutableListOf<Pair<Position, Move>>()
        for (step in path) {
            if (isPlayerMove) {
                val before = position
                Bot.observeOpponentMove(before, Side.WHITE, step)
                observations += before to step
            }
            apply(step)
        }
        if (isPlayerMove) commitPlayerMoveAction(undoSnapshot, observations)
        return completeMoveIfNeeded()
    }

    private fun captureFirstPlayerMoveSnapshot(): PlayerMoveUndoSnapshot? {
        if (playerMoveActionsThisTurn != 0) return null
        return PlayerMoveUndoSnapshot(
            position = position,
            turnPaths = turnPaths.map { it.toList() },
            dice = dice.toList(),
            lastRolledDice = lastRolledDice.toList(),
            usedDice = usedDice.toList(),
            whiteTurn = whiteTurn,
            gameOver = gameOver,
            result = result,
            lastMessage = lastMessage,
            headMoves = headMoves,
            isDoubleRoll = isDoubleRoll,
            allowTwoFromHead = allowTwoFromHead,
            secondPlayerFirstTurnPending = secondPlayerFirstTurnPending,
            awaitingOpeningRoll = awaitingOpeningRoll
        )
    }

    private fun commitPlayerMoveAction(
        snapshot: PlayerMoveUndoSnapshot?,
        observations: List<Pair<Position, Move>>
    ) {
        firstPlayerMoveSnapshot = snapshot?.copy(observations = observations.toList())
        playerMoveActionsThisTurn++
    }

    /** Отменяет только первое действие игрока текущего хода; бот и следующие ходы не затрагиваются. */
    fun undoFirstPlayerMove(): Boolean {
        val snapshot = firstPlayerMoveSnapshot ?: return false
        if (gameOver) return false

        snapshot.observations.asReversed().forEach { (before, move) ->
            Bot.unobserveOpponentMove(before, Side.WHITE, move)
        }
        position = snapshot.position
        turnPaths = snapshot.turnPaths.map { it.toList() }
        dice = snapshot.dice.toMutableList()
        lastRolledDice = snapshot.lastRolledDice.toList()
        usedDice = snapshot.usedDice.toMutableList()
        whiteTurn = snapshot.whiteTurn
        gameOver = snapshot.gameOver
        result = snapshot.result
        lastMessage = snapshot.lastMessage
        headMoves = snapshot.headMoves
        isDoubleRoll = snapshot.isDoubleRoll
        allowTwoFromHead = snapshot.allowTwoFromHead
        secondPlayerFirstTurnPending = snapshot.secondPlayerFirstTurnPending
        awaitingOpeningRoll = snapshot.awaitingOpeningRoll
        firstPlayerMoveSnapshot = null
        playerMoveActionsThisTurn = 0
        return true
    }

    private fun completeMoveIfNeeded(): Boolean {
        val side = if (whiteTurn) Side.WHITE else Side.BLACK
        if (position.off(side) >= 15) {
            finishGame(side)
            return true
        }
        if (dice.isEmpty() || legalMoves().isEmpty()) endTurn()
        else lastMessage = "Сделайте следующий ход"
        return true
    }


    private fun finishGame(winner: Side) {
        val type = Rules.classifyResult(position, winner.opponent())
        result = GameResult(winner, type)
        gameOver = true
        val scoreText = when (type.points) {
            1 -> "1 очко"
            2, 3, 4 -> type.points.toString() + " очка"
            else -> type.points.toString() + " очков"
        }
        lastMessage = if (winner == Side.WHITE) {
            "Победа! Вы выиграли — " + type.title.lowercase() + " (" + scoreText + ")"
        } else {
            "Поражение: бот выиграл — " + type.title.lowercase() + " (" + scoreText + ")"
        }
    }

    private fun apply(move: Move) {
        val side = if (whiteTurn) Side.WHITE else Side.BLACK
        // Сохраняем ограничение на полный бросок: первый выбранный шаг
        // обязан оставлять хотя бы одно продолжение максимальной длины.
        turnPaths = turnPaths.filter { it.firstOrNull() == move }.map { it.drop(1) }
        position = Rules.apply(position, side, move)
        if (move.from == side.head) headMoves++
        usedDice.add(move.die)
        dice.remove(move.die)
    }

    private fun endTurn() {
        dice.clear()
        usedDice.clear()
        turnPaths = emptyList()
        whiteTurn = !whiteTurn
        headMoves = 0
        isDoubleRoll = false
        allowTwoFromHead = false
        lastMessage = if (whiteTurn) "Ваш ход — белые. Бросьте кубики" else "Ход бота…"
    }

    /**
     * Подготавливает ход бота. Бросок выполняется здесь только если это не
     * первый бросок партии, уже переданный победителю openingRoll().
     */
    fun prepareBotTurn(): Boolean {
        if (gameOver || whiteTurn) return false
        if (dice.isEmpty()) roll()
        if (gameOver || whiteTurn) return false
        if (dice.isNotEmpty() && legalMoves().isEmpty()) {
            endTurn()
            return false
        }
        return !whiteTurn && dice.isNotEmpty()
    }

    /** Выполняет ровно один ход бота, чтобы интерфейс успел показать анимацию. */
    fun botStep(): Move? {
        if (gameOver || whiteTurn || dice.isEmpty()) return null
        val moves = legalMoves()
        if (moves.isEmpty()) {
            endTurn()
            return null
        }
        val chosen = Bot.chooseMove(
            position, Side.BLACK, moves, dice, headMoves, difficulty, allowTwoFromHead,
            orionStrategy = if (difficulty == 6) OrionStrategy.GREEDY else OrionStrategy.FULL_TURN
        )
        // После первого фактического ответа бота отмена предыдущего хода закрывается.
        firstPlayerMoveSnapshot = null
        apply(chosen)
        if (position.blackOff >= 15) {
            finishGame(Side.BLACK)
        } else if (dice.isEmpty() || legalMoves().isEmpty()) {
            endTurn()
        } else {
            lastMessage = "Бот делает ход"
        }
        return chosen
    }

    /** Синхронный вариант оставлен для тестов и неинтерактивных сценариев. */
    fun botTurn() {
        if (!prepareBotTurn()) return
        var guard = 0
        while (!gameOver && !whiteTurn && dice.isNotEmpty() && guard++ < 4) {
            botStep()
        }
    }
}
