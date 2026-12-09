package ru.cosmosa27.backgammon

import kotlin.random.Random

/** Игровой фасад для интерфейса. Все проверки ходов выполняет чистый Rules.kt. */
class GameEngine(
    private val diceSource: () -> Pair<Int, Int> = {
        Random.nextInt(1, 7) to Random.nextInt(1, 7)
    }
) {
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
    private var headMoves = 0
    private var isDoubleRoll = false
    private var allowTwoFromHead = false
    private var secondPlayerFirstTurnPending = false
    var awaitingOpeningRoll = true
        private set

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
        isDoubleRoll = false
        allowTwoFromHead = false
        secondPlayerFirstTurnPending = false
        awaitingOpeningRoll = true
        lastMessage = "Нажмите на кубики для первого броска"
    }

    fun openingRoll() {
        if (gameOver || dice.isNotEmpty() || !awaitingOpeningRoll) return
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
        val (a, b) = diceSource()
        isDoubleRoll = a == b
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
        if (whiteTurn) Bot.observeOpponentMove(position, Side.WHITE, step)
        apply(step)
        return completeMoveIfNeeded()
    }

    /** Одно касание перемещает одну шашку; сумма костей доступна только для её непрерывного маршрута. */
    fun moveTo(from: Int, to: Int): Boolean {
        if (gameOver) return false
        val path = legalMovePath(from, to)
        if (path.isEmpty()) return false
        for (step in path) {
            if (whiteTurn) Bot.observeOpponentMove(position, Side.WHITE, step)
            apply(step)
        }
        return completeMoveIfNeeded()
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
        val chosen = when (difficulty.coerceIn(1, 6)) {
            1 -> Bot.chooseMove(position, Side.BLACK, moves, dice, headMoves, 5, allowTwoFromHead)
            2 -> Bot.chooseMove(position, Side.BLACK, moves, dice, headMoves, 2, allowTwoFromHead)
            3 -> Bot.chooseMove(position, Side.BLACK, moves, dice, headMoves, 1, allowTwoFromHead)
            4 -> NeuralExpectiminimax.chooseMove(
                position, Side.BLACK, dice, headMoves, allowTwoFromHead,
                moves, neural64Model ?: error("Neural 64 model is not loaded"), depth = 1
            )
            5 -> chooseNeural128Move(
                moves, neural128Model ?: error("Neural 128 model is not loaded")
            )
            else -> SuperBot.chooseMove(
                position, Side.BLACK, dice, headMoves, allowTwoFromHead, moves
            )
        }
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

    private var neural64Model: NeuralPositionEvaluator? = null
    private var neural128Model: NeuralValueNetworkV2? = null

    internal fun setNeuralModels(neural64: NeuralPositionEvaluator, neural128: NeuralValueNetworkV2) {
        neural64Model = neural64
        neural128Model = neural128
    }

    private fun chooseNeural128Move(legalFirstMoves: List<Move>, evaluator: NeuralValueNetworkV2): Move {
        val candidates = turnPaths.filter { it.isNotEmpty() && it.first() in legalFirstMoves }
            .distinctBy { path ->
                var next = position
                for (move in path) next = Rules.apply(next, Side.BLACK, move)
                listOf(next.points, next.whiteOff, next.blackOff)
            }
        val best = candidates.maxByOrNull { path ->
            var next = position
            for (move in path) next = Rules.apply(next, Side.BLACK, move)
            if (next.off(Side.BLACK) >= 15) 1.0 else evaluator.probability(next, Side.BLACK)
        }
        return best?.firstOrNull()?.takeIf { it in legalFirstMoves } ?: legalFirstMoves.first()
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
