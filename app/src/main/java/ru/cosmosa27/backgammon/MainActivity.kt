package ru.cosmosa27.backgammon

import android.app.Activity
import android.app.AlertDialog
import android.content.pm.ActivityInfo
import android.graphics.*
import android.os.Bundle
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.animation.ValueAnimator
import android.view.animation.DecelerateInterpolator
import android.widget.*
import kotlin.math.max
import kotlin.math.min
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.PI

class MainActivity : Activity() {
    private val game = GameEngine()
    private lateinit var root: LinearLayout
    private var wins = 0
    private var losses = 0
    private var playerPoints = 0
    private var botPoints = 0
    private var selected = -1
    private var matchRecorded = false
    private var gameSessionId = 0
    private lateinit var gameAudio: GameAudio
    private var musicEnabled = true
    private var effectsEnabled = true
    private var hasActiveGame = false
    private var trainingMode = false
    private var trainingSession: HumanTrainingSession? = null
    private var trainingSessionSaved = false
    private val trainingExportRequestCode = 4107

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        requestedOrientation = ActivityInfo.SCREEN_ORIENTATION_LANDSCAPE
        val prefs = getSharedPreferences("history", MODE_PRIVATE)
        wins = prefs.getInt("wins", 0)
        losses = prefs.getInt("losses", 0)
        playerPoints = prefs.getInt("playerPoints", 0)
        botPoints = prefs.getInt("botPoints", 0)
        val audioPrefs = getSharedPreferences("history", MODE_PRIVATE)
        musicEnabled = audioPrefs.getBoolean("musicEnabled", audioPrefs.getBoolean("soundEnabled", true))
        effectsEnabled = audioPrefs.getBoolean("effectsEnabled", true)
        gameAudio = GameAudio(this).apply {
            setMusicEnabled(musicEnabled)
            setEffectsEnabled(effectsEnabled)
        }
        showMenu()
    }

    private fun dp(value: Int): Int =
        (value * resources.displayMetrics.density + 0.5f).toInt()

    private fun makeRoot() = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        gravity = Gravity.CENTER
        setPadding(dp(18), dp(8), dp(18), dp(8))
        setBackground(android.graphics.drawable.GradientDrawable(android.graphics.drawable.GradientDrawable.Orientation.TOP_BOTTOM, intArrayOf(0xFF241711.toInt(), 0xFF493021.toInt(), 0xFF1D120D.toInt())).apply { cornerRadius = 0f })
    }

    private fun label(text: String, size: Float, color: Int = 0xFFF1E7D2.toInt()) =
        TextView(this).apply {
            this.text = text
            textSize = size
            setTextColor(color)
            gravity = Gravity.CENTER
            typeface = Typeface.create("serif", Typeface.BOLD)
            maxLines = 1
            ellipsize = android.text.TextUtils.TruncateAt.END
            setPadding(8, 4, 8, 4)
        }

    private fun actionButton(text: String, action: () -> Unit) =
        Button(this).apply {
            this.text = text
            textSize = 15f
            isAllCaps = false
            setTextColor(0xFFF5EAD4.toInt())
            background = android.graphics.drawable.GradientDrawable().apply {
                setColor(0xFF43251A.toInt())
                cornerRadius = dp(7).toFloat()
                setStroke(dp(1), 0xFFD0AD72.toInt())
            }
            setPadding(dp(10), dp(5), dp(10), dp(5))
            setOnClickListener { action() }
        }

    private fun showMenu() {
        window.decorView.systemUiVisibility = View.SYSTEM_UI_FLAG_VISIBLE
        if (::root.isInitialized) {
            (root.findViewWithTag<View>("board") as? BoardView)?.cancelAnimations()
        }
        gameSessionId++
        selected = -1
        root = makeRoot()
        root.addView(label("ДЛИННЫЕ НАРДЫ", 34f), LinearLayout.LayoutParams(-1, 0, 1f))
        root.addView(label("Сложность бота (обычная игра)", 16f))
        val levels = Spinner(this).apply {
            val options = listOf("1 — Новичок", "2 — Лёгкий", "3 — Средний", "4 — Сильный", "5 — Мастер")
            adapter = object : ArrayAdapter<String>(
                this@MainActivity, android.R.layout.simple_spinner_item, options
            ) {
                private fun row(position: Int, dropdown: Boolean): TextView {
                    val value = getItem(position).orEmpty()
                    return TextView(this@MainActivity).apply {
                        text = value
                        textSize = 16f
                        gravity = Gravity.CENTER
                        setTextColor(0xFFF2DDB8.toInt())
                        setPadding(
                            this@MainActivity.dp(12), this@MainActivity.dp(9),
                            this@MainActivity.dp(12), this@MainActivity.dp(9)
                        )
                        if (dropdown) setBackgroundColor(0xFF382217.toInt())
                    }
                }

                override fun getView(position: Int, convertView: View?, parent: android.view.ViewGroup): View =
                    row(position, false)

                override fun getDropDownView(position: Int, convertView: View?, parent: android.view.ViewGroup): View =
                    row(position, true)
            }
            background = android.graphics.drawable.GradientDrawable().apply {
                setColor(0xFF2C1912.toInt())
                cornerRadius = dp(6).toFloat()
                setStroke(dp(1), 0xFFC49A61.toInt())
            }
            setSelection((game.difficulty - 1).coerceIn(0, 4))
            onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onNothingSelected(parent: AdapterView<*>?) {}
                override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                    game.difficulty = position + 1
                }
            }
        }
        root.addView(levels, LinearLayout.LayoutParams(dp(300), dp(52)))
        root.addView(actionButton(if (hasActiveGame && !game.gameOver) "ПРОДОЛЖИТЬ ИГРУ" else "ИГРАТЬ ПРОТИВ БОТА") {
            if (!hasActiveGame || game.gameOver) trainingMode = false
            startGame()
        }, LinearLayout.LayoutParams(dp(300), dp(54)))
        root.addView(actionButton("ОБУЧЕНИЕ ИИ — 2 ИГРОКА") {
            if (hasActiveGame && !game.gameOver) {
                AlertDialog.Builder(this@MainActivity)
                    .setTitle("Начать обучение?")
                    .setMessage("Текущая партия будет оставлена. Начать новую партию, управляя обеими сторонами?")
                    .setNegativeButton("Отмена", null)
                    .setPositiveButton("Начать") { _, _ ->
                        if (trainingMode) persistTrainingSession(false)
                        hasActiveGame = false
                        trainingMode = true
                        startGame()
                    }.show()
            } else {
                trainingMode = true
                startGame()
            }
        }, LinearLayout.LayoutParams(dp(300), dp(52)))
        root.addView(label("Записывает позиции, варианты и выбранные ходы для обучения", 11f, 0xFFC9AE8B.toInt()))
        root.addView(actionButton("ЭКСПОРТ ЗАПИСЕЙ ИИ") { exportTrainingData() }, LinearLayout.LayoutParams(dp(300), dp(48)))
        root.addView(actionButton("СТАТИСТИКА") { showStatistics() }, LinearLayout.LayoutParams(dp(300), dp(48)))
        val audioButtons = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        audioButtons.addView(actionButton(if (musicEnabled) "МУЗЫКА: ВКЛ" else "МУЗЫКА: ВЫКЛ") {
            musicEnabled = !musicEnabled
            gameAudio.setMusicEnabled(musicEnabled)
            getSharedPreferences("history", MODE_PRIVATE).edit().putBoolean("musicEnabled", musicEnabled).apply()
            showMenu()
        }, LinearLayout.LayoutParams(0, dp(48), 1f).apply { marginEnd = dp(5) })
        audioButtons.addView(actionButton(if (effectsEnabled) "ЗВУКИ: ВКЛ" else "ЗВУКИ: ВЫКЛ") {
            effectsEnabled = !effectsEnabled
            gameAudio.setEffectsEnabled(effectsEnabled)
            getSharedPreferences("history", MODE_PRIVATE).edit().putBoolean("effectsEnabled", effectsEnabled).apply()
            showMenu()
        }, LinearLayout.LayoutParams(0, dp(48), 1f).apply { marginStart = dp(5) })
        root.addView(audioButtons, LinearLayout.LayoutParams(dp(300), dp(48)))
        root.addView(label("Натуральное дерево • матовые фишки • офлайн", 13f, 0xFFC9AE8B.toInt()))
        setContentView(root)
    }

    private fun startGame() {
        gameSessionId++
        selected = -1
        showGame()

        // Возвращаемся к сохранённому состоянию текущей партии.
        if (hasActiveGame && !game.gameOver) {
            when {
                game.awaitingOpeningRoll -> rollForPlayer()
                trainingMode -> refreshBoard()
                !game.whiteTurn -> runBotTurn()
                game.dice.isEmpty() -> startPlayerTurn()
                else -> refreshBoard()
            }
            return
        }

        game.reset()
        hasActiveGame = true
        matchRecorded = false
        if (trainingMode) {
            trainingSession = HumanTrainingSession()
            trainingSessionSaved = false
        } else {
            trainingSession = null
            trainingSessionSaved = true
        }
        // Первый бросок определяет, кто начинает партию.
        rollForPlayer()
    }

    private fun showGame() {
        root = makeRoot()
        root.setPadding(0, 0, 0, 0)
        // Игровой режим без панелей: доска занимает всю высоту экрана.
        window.decorView.systemUiVisibility =
            View.SYSTEM_UI_FLAG_FULLSCREEN or
            View.SYSTEM_UI_FLAG_HIDE_NAVIGATION or
            View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY or
            View.SYSTEM_UI_FLAG_LAYOUT_STABLE
        val board = BoardView()
        board.tag = "board"
        root.addView(board, LinearLayout.LayoutParams(-1, -1))
        setContentView(root)
    }

    private fun refreshBoard() {
        root.findViewWithTag<View>("board")?.invalidate()
    }

    private fun playDice() { gameAudio.playDice() }
    private fun playMove() { gameAudio.playMove() }

    private fun rollForPlayer() {
        if (!game.whiteTurn || game.gameOver || game.dice.isNotEmpty()) return
        if (game.awaitingOpeningRoll) game.openingRoll() else return
        playDice()
        (root.findViewWithTag<View>("board") as? BoardView)?.startDiceRoll()
        refreshBoard()
        if (trainingMode) {
            game.passOpeningTurnIfNoMoves()
            val openingSide = if (game.whiteTurn) "белые" else "чёрные"
            Toast.makeText(this, "Начинают $openingSide. Нажмите на доску для броска", Toast.LENGTH_LONG).show()
            refreshBoard()
        } else if (!game.whiteTurn && !game.gameOver) {
            runBotTurn()
        }
    }

    private fun runBotTurn(session: Int = gameSessionId) {
        if (session != gameSessionId || game.gameOver || game.whiteTurn) return
        val hadOpeningDice = game.dice.isNotEmpty()
        val ready = game.prepareBotTurn()
        if (!hadOpeningDice && game.lastRolledDice.isNotEmpty()) {
            playDice()
            (root.findViewWithTag<View>("board") as? BoardView)?.startDiceRoll()
        }
        if (!ready) {
            refreshBoard()
            if (session == gameSessionId && !game.gameOver && game.whiteTurn && game.dice.isEmpty()) {
                root.findViewWithTag<View>("board")?.postDelayed({ startPlayerTurn(session) }, 1850)
            }
            return
        }
        refreshBoard()
        root.findViewWithTag<View>("board")?.postDelayed({ runBotStep(session) }, 1850)
    }

    /** Бот делает по одной шашечной операции: ход виден, доска перерисовывается между ходами. */
    private fun runBotStep(session: Int) {
        if (session != gameSessionId || game.gameOver || game.whiteTurn) return
        val move = game.botStep()
        if (move != null) {
            (root.findViewWithTag<View>("board") as? BoardView)
                ?.animateMove(move, Side.BLACK)
        }
        finishIfNeeded()
        refreshBoard()
        if (!game.gameOver && !game.whiteTurn && game.dice.isNotEmpty()) {
            root.findViewWithTag<View>("board")?.postDelayed({ runBotStep(session) }, 2050)
        } else if (session == gameSessionId && !game.gameOver && game.whiteTurn && game.dice.isEmpty()) {
            root.findViewWithTag<View>("board")?.postDelayed({ startPlayerTurn(session) }, 2050)
        }
    }

    /** Автоматический бросок перед каждым ходом белых, кроме первого броска партии. */
    private fun startPlayerTurn(session: Int = gameSessionId) {
        if (session != gameSessionId || game.gameOver || !game.whiteTurn || game.dice.isNotEmpty()) return
        game.roll()
        playDice()
        (root.findViewWithTag<View>("board") as? BoardView)?.startDiceRoll()
        refreshBoard()
        if (!game.gameOver && !game.whiteTurn) {
            root.findViewWithTag<View>("board")?.postDelayed({ runBotTurn(session) }, 1850)
        }
    }

    private fun finishIfNeeded() {
        if (!game.gameOver || matchRecorded) return
        matchRecorded = true
        hasActiveGame = false
        val result = game.result
        if (trainingMode) {
            persistTrainingSession(true)
            AlertDialog.Builder(this)
                .setTitle("Партия записана для обучения")
                .setMessage(game.lastMessage + "\n\nЗаписано сессий: " +
                    getSharedPreferences("history", MODE_PRIVATE).getInt("trainingSessionsRecorded", 0) +
                    "\nДанные сохранены в cosmos_ai_human_games.jsonl во внутренней памяти приложения. Веса моделей не менялись.")
                .setPositiveButton("В главное меню") { _, _ -> showMenu() }
                .setNegativeButton("Ещё партию") { _, _ -> startGame() }
                .setCancelable(false).show()
            return
        }
        if (result?.winner == Side.WHITE) {
            wins++
            playerPoints += result.type.points
        } else {
            losses++
            botPoints += result?.type?.points ?: 1
        }
        saveStats()
        gameAudio.playWin()
        AlertDialog.Builder(this)
            .setTitle(if (result?.winner == Side.WHITE) "Победа!" else "Партия окончена")
            .setMessage(game.lastMessage + "\n\nПобед: $wins   Поражений: $losses" +
                "\nОчки: Вы — $playerPoints   Бот — $botPoints")
            .setPositiveButton("В главное меню") { _, _ -> showMenu() }
            .setNegativeButton("Ещё партию") { _, _ -> startGame() }
            .setCancelable(false).show()
    }

    private fun recordLoss() {
        if (matchRecorded || game.gameOver) return
        matchRecorded = true
        losses++
        botPoints++
        saveStats()
    }

    private fun saveStats() {
        getSharedPreferences("history", MODE_PRIVATE).edit()
            .putInt("wins", wins).putInt("losses", losses)
            .putInt("playerPoints", playerPoints).putInt("botPoints", botPoints).apply()
    }

    private fun persistTrainingSession(completedGame: Boolean) {
        if (!trainingMode || trainingSessionSaved) return
        val session = trainingSession ?: return
        if (!session.hasData) {
            trainingSessionSaved = true
            return
        }
        try {
            val result = game.result
            val line = session.toJsonLine(
                winner = if (completedGame) result?.winner else null,
                resultType = if (completedGame) result?.type else null,
                completedGame = completedGame
            )
            java.io.File(filesDir, "cosmos_ai_human_games.jsonl").appendText(line + "\n", Charsets.UTF_8)
            val prefs = getSharedPreferences("history", MODE_PRIVATE)
            prefs.edit().putInt("trainingSessionsRecorded", prefs.getInt("trainingSessionsRecorded", 0) + 1).apply()
            trainingSessionSaved = true
            Toast.makeText(this, "Игровой опыт Cosmos AI сохранён", Toast.LENGTH_SHORT).show()
        } catch (error: Exception) {
            Toast.makeText(this, "Не удалось сохранить обучение: ${error.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun ensureTrainingTurnStarted() {
        if (!trainingMode) return
        val session = trainingSession ?: return
        if (!session.hasOpenTurn) {
            session.beginTurn(
                position = game.positionSnapshot(),
                side = game.currentSide(),
                dice = game.dice.toList(),
                legalPaths = game.currentLegalPaths()
            )
        }
    }

    private fun recordTrainingMove(path: List<Move>, wasWhiteTurn: Boolean) {
        if (!trainingMode) return
        trainingSession?.recordChosenMoves(path)
        if (game.gameOver || game.whiteTurn != wasWhiteTurn) {
            trainingSession?.completeTurn()
            if (!game.gameOver) {
                val nextSide = if (game.whiteTurn) "белые" else "чёрные"
                Toast.makeText(this, "Теперь ходят $nextSide. Нажмите на доску для броска", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun confirmExit() {
        if (game.gameOver) { showMenu(); return }

        // Собственный вертикальный блок: Android не сможет скрыть третью кнопку
        // из-за узкой горизонтальной панели AlertDialog в альбомной ориентации.
        val dialog = AlertDialog.Builder(this)
            .setTitle("Покинуть партию?")
            .setMessage("Если выйти сейчас, партия будет засчитана как поражение.")
            .create()

        val actions = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(4), dp(20), dp(12))
        }
        fun addAction(text: String, action: () -> Unit) {
            actions.addView(actionButton(text, action), LinearLayout.LayoutParams(-1, dp(48)).apply {
                bottomMargin = dp(8)
            })
        }
        addAction("Продолжить игру") { dialog.dismiss() }
        addAction("В меню") {
            dialog.dismiss()
            if (trainingMode) persistTrainingSession(false)
            hasActiveGame = false
            showMenu()
        }
        addAction("Сдаться и выйти") {
            dialog.dismiss()
            if (trainingMode) persistTrainingSession(false) else recordLoss()
            hasActiveGame = false
            showMenu()
        }
        dialog.setView(actions)
        dialog.setCancelable(true)
        dialog.show()
    }

    private fun exportTrainingData() {
        val source = java.io.File(filesDir, "cosmos_ai_human_games.jsonl")
        if (!source.exists() || source.length() == 0L) {
            Toast.makeText(this, "Пока нет записанных партий для экспорта", Toast.LENGTH_SHORT).show()
            return
        }
        val intent = android.content.Intent(android.content.Intent.ACTION_CREATE_DOCUMENT).apply {
            addCategory(android.content.Intent.CATEGORY_OPENABLE)
            type = "application/x-ndjson"
            putExtra(android.content.Intent.EXTRA_TITLE, "cosmos_ai_human_games.jsonl")
        }
        startActivityForResult(intent, trainingExportRequestCode)
    }

    @Deprecated("Deprecated in Android API")
    override fun onActivityResult(
        requestCode: Int,
        resultCode: Int,
        data: android.content.Intent?
    ) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != trainingExportRequestCode ||
            resultCode != Activity.RESULT_OK || data?.data == null) return
        try {
            val source = java.io.File(filesDir, "cosmos_ai_human_games.jsonl")
            contentResolver.openOutputStream(data.data!!)?.use { output ->
                source.inputStream().use { input -> input.copyTo(output) }
            } ?: throw IllegalStateException("Не удалось открыть выбранный файл")
            Toast.makeText(this, "Экспорт игровых записей завершён", Toast.LENGTH_LONG).show()
        } catch (error: Exception) {
            Toast.makeText(this, "Ошибка экспорта: ${error.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun showStatistics() {
        val total = wins + losses
        val percent = if (total == 0) 0 else wins * 100 / total
        AlertDialog.Builder(this).setTitle("Статистика игр")
            .setMessage("Всего партий: $total\nПобеды: $wins\nПоражения: $losses\nПроцент побед: $percent%\nОчки: Вы — $playerPoints   Бот — $botPoints")
            .setPositiveButton("Назад", null).show()
    }

    @Deprecated("Deprecated in Android API")
    override fun onBackPressed() { confirmExit() }

    override fun onResume() {
        super.onResume()
        if (::gameAudio.isInitialized) gameAudio.start()
    }

    override fun onPause() {
        if (::gameAudio.isInitialized) gameAudio.stop()
        super.onPause()
    }

    override fun onDestroy() {
        gameSessionId++
        if (::gameAudio.isInitialized) gameAudio.release()
        super.onDestroy()
    }

    inner class BoardView : View(this) {
        private val p = Paint(Paint.ANTI_ALIAS_FLAG)
        private var diceRotation = 0f
        private var diceScale = 1f
        private var diceFlipScaleX = 1f
        private var diceAnimationValues = emptyList<Int>()
        private var isDiceAnimating = false
        private var diceAnimator: ValueAnimator? = null
        private var moveAnimator: ValueAnimator? = null
        private var movingFrom: PointF? = null
        private var movingTo: PointF? = null
        private var movingSide = Side.WHITE
        private var movingToIndex = -1
        private var movingFromIndex = -1
        private var animationMoves = emptyList<Move>()
        private var animationPoints = IntArray(24)
        private var animationSide = Side.WHITE
        private var animationStep = 0
        private var movingProgress = 0f
        private var pointWidth = 0f
        private var leftStart = 0f
        private var rightStart = 0f
        private var topEdge = 0f
        private var bottomEdge = 0f
        private var middle = 0f
        private var barWidth = 0f
        private var leftGutter = RectF()
        private var rightGutter = RectF()
        private var leftOffHitArea = RectF()
        private var rightOffHitArea = RectF()
        private var legalTargets = emptySet<Int>()

        init {
            setLayerType(View.LAYER_TYPE_SOFTWARE, null)
        }

        fun cancelAnimations() {
            diceAnimator?.cancel()
            moveAnimator?.removeAllListeners()
            moveAnimator?.cancel()
            isDiceAnimating = false
            movingFrom = null
            movingTo = null
            movingFromIndex = -1
            movingToIndex = -1
            movingProgress = 0f
            invalidate()
        }

        fun startDiceRoll() {
            diceAnimator?.cancel()
            diceAnimationValues = game.lastRolledDice.take(2).ifEmpty { game.dice.take(2) }
            if (diceAnimationValues.isEmpty()) return
            isDiceAnimating = true
            diceAnimator = ValueAnimator.ofFloat(0f, 1f).apply {
                duration = 1800L
                interpolator = DecelerateInterpolator()
                addUpdateListener { animator ->
                    val t = animator.animatedValue as Float
                    diceRotation = 1080f * (1f - t)
                    diceScale = 0.82f + 0.18f * t + (1f - t) * 0.10f
                    diceFlipScaleX = 0.18f + 0.82f * abs(cos(t * PI * 6.0)).toFloat()
                    if (t >= 1f) {
                        isDiceAnimating = false
                        diceRotation = 0f
                        diceScale = 1f
                        diceFlipScaleX = 1f
                    }
                    invalidate()
                }
                start()
            }
        }

        fun animateMove(move: Move, side: Side) = animateMovePath(listOf(move), side)

        /**
         * Показывает каждый шаг выбранного маршрута отдельно.
         * Состояние игры уже обновлено движком, поэтому восстанавливаем исходную
         * расстановку временного массива обратным проходом по маршруту.
         */
        fun animateMovePath(moves: List<Move>, side: Side) {
            if (moves.isEmpty()) return
            moveAnimator?.removeAllListeners()
            moveAnimator?.cancel()
            animationMoves = moves
            animationSide = side
            animationStep = 0
            animationPoints = game.points
            for (step in moves.asReversed()) {
                if (step.to in 0..23) animationPoints[step.to] -= side.sign
                animationPoints[step.from] += side.sign
            }
            startNextMoveAnimation()
        }

        private fun startNextMoveAnimation() {
            if (animationStep >= animationMoves.size) {
                movingFrom = null
                movingTo = null
                movingToIndex = -1
                movingFromIndex = -1
                movingProgress = 0f
                invalidate()
                return
            }

            val step = animationMoves[animationStep]
            val side = animationSide
            val sourceCount = kotlin.math.abs(animationPoints[step.from]).coerceAtLeast(1)
            val sourceCenter = pointCenter(step.from, sourceCount)
            movingFrom = sourceCenter
            movingTo = if (step.to == -1) {
                // Белые шашки всегда летят в правый желоб, чёрные — в левый.
                val targetGutter = if (side == Side.WHITE) rightGutter else leftGutter
                PointF(targetGutter.centerX(), sourceCenter.y)
            } else {
                pointCenter(step.to, kotlin.math.abs(animationPoints[step.to]) + 1)
            }
            movingSide = side
            movingToIndex = step.to
            movingFromIndex = step.from
            movingProgress = 0f
            playMove()
            moveAnimator = ValueAnimator.ofFloat(0f, 1f).apply {
                duration = 240L
                interpolator = DecelerateInterpolator()
                addUpdateListener {
                    movingProgress = it.animatedValue as Float
                    invalidate()
                }
                addListener(object : android.animation.AnimatorListenerAdapter() {
                    override fun onAnimationEnd(animation: android.animation.Animator) {
                        animationPoints[step.from] -= side.sign
                        if (step.to in 0..23) animationPoints[step.to] += side.sign
                        animationStep++
                        startNextMoveAnimation()
                    }
                })
                start()
            }
        }

        private fun pointCenter(index: Int, stackCount: Int): PointF {
            val upper = index in 0..11
            val col = if (upper) 11 - index else index - 12
            val x = if (col < 6) leftStart + (col + 0.5f) * pointWidth
                else rightStart + (col - 6 + 0.5f) * pointWidth
            val radius = min(pointWidth * 0.39f, height * 0.075f).coerceAtLeast(7f)
            val step = min(radius * 1.5f, (middle - topEdge - 22f) / 5.2f)
            val visibleLevel = (stackCount - 1).coerceIn(0, 4)
            val y = if (upper) topEdge + radius + visibleLevel * step
                else bottomEdge - radius - visibleLevel * step
            return PointF(x, y)
        }

        override fun onDetachedFromWindow() {
            diceAnimator?.cancel()
            moveAnimator?.cancel()
            super.onDetachedFromWindow()
        }

        override fun onDraw(canvas: Canvas) {
            super.onDraw(canvas)
            val w = width.toFloat()
            val h = height.toFloat()
            canvas.drawColor(0xFF1B241C.toInt())
            val outer = RectF(dp(12).toFloat(), dp(10).toFloat(), w - dp(12), h - dp(10))
            p.shader = LinearGradient(outer.left, outer.top, outer.right, outer.bottom, 0xFF9A683F.toInt(), 0xFF321B12.toInt(), Shader.TileMode.CLAMP)
            p.setShadowLayer(dp(12).toFloat(), 0f, dp(6).toFloat(), 0xCC000000.toInt())
            canvas.drawRoundRect(outer, dp(18).toFloat(), dp(18).toFloat(), p)
            p.clearShadowLayer()
            p.shader = null
            p.color = 0x66F7D69A
            val gutterWidth = max(dp(34).toFloat(), w * 0.045f)
            val inner = RectF(dp(24).toFloat() + gutterWidth, dp(22).toFloat(), w - dp(24).toFloat() - gutterWidth, h - dp(22).toFloat())
            p.shader = LinearGradient(inner.left, inner.top, inner.right, inner.bottom, 0xFF68483B.toInt(), 0xFF3B241E.toInt(), Shader.TileMode.CLAMP)
            canvas.drawRoundRect(inner, dp(9).toFloat(), dp(9).toFloat(), p)
            p.shader = null
            // Многослойная лакированная древесина и тонкие волокна.
            p.style = Paint.Style.STROKE
            p.strokeWidth = dp(2).toFloat()
            p.color = 0xFFD7B477.toInt()
            canvas.drawRoundRect(outer, dp(18).toFloat(), dp(18).toFloat(), p)
            p.strokeWidth = dp(3).toFloat()
            p.color = 0xFF29150E.toInt()
            canvas.drawRoundRect(RectF(dp(17).toFloat(), dp(15).toFloat(), w - dp(17), h - dp(15)), dp(14).toFloat(), dp(14).toFloat(), p)
            p.style = Paint.Style.FILL
            drawWoodGrain(canvas, outer)
            leftGutter = RectF(outer.left + dp(8), inner.top + dp(5), inner.left - dp(5), inner.bottom - dp(5))
            rightGutter = RectF(inner.right + dp(5), inner.top + dp(5), outer.right - dp(8), inner.bottom - dp(5))
            // Вся боковая полоса, а не только узкая внутренняя часть желоба, принимает касание.
            leftOffHitArea = RectF(outer.left, inner.top, inner.left + dp(4), inner.bottom)
            rightOffHitArea = RectF(inner.right - dp(12), outer.top, outer.right, outer.bottom)
            p.color = 0x5530140B
            canvas.drawRoundRect(RectF(inner.left + 3f, inner.top + 3f, inner.right - 3f, inner.bottom - 3f), 7f, 7f, p)
            barWidth = max(dp(48).toFloat(), w * 0.075f)
            val halfWidth = (inner.width() - barWidth - 20f) / 2f
            pointWidth = halfWidth / 6f
            leftStart = inner.left + 10f
            rightStart = inner.centerX() + barWidth / 2f
            topEdge = inner.top + 8f
            bottomEdge = inner.bottom - 8f
            middle = inner.centerY()

            // Сначала рассчитана геометрия пунктов: drawOffTray использует pointWidth
            // для того же радиуса фишки, что и игровое поле.
            val whiteInFlight = if (movingFrom != null && movingToIndex == -1 && movingSide == Side.WHITE) 1 else 0
            val blackInFlight = if (movingFrom != null && movingToIndex == -1 && movingSide == Side.BLACK) 1 else 0
            val canBearOffSelected = selected >= 0 && game.legalMovePath(selected, -1).isNotEmpty()
            // Белые шашки — в правом желобе, чёрные — в левом.
            drawOffTray(canvas, rightGutter, (game.whiteBarredOff - whiteInFlight).coerceAtLeast(0), true, canBearOffSelected)
            drawOffTray(canvas, leftGutter, (game.blackBarredOff - blackInFlight).coerceAtLeast(0), false)
            for (col in 0..11) {
                val x = if (col < 6) leftStart + col * pointWidth else rightStart + (col - 6) * pointWidth
                val topIndex = 11 - col
                val bottomIndex = 12 + col
                drawPoint(canvas, x, topEdge, middle - dp(15), col, topIndex, true)
                drawPoint(canvas, x, middle + dp(15), bottomEdge, col, bottomIndex, false)
                drawStack(canvas, topIndex, x + pointWidth / 2f, topEdge, true)
                drawStack(canvas, bottomIndex, x + pointWidth / 2f, bottomEdge, false)
            }
            p.shader = LinearGradient(inner.centerX() - barWidth / 2f, middle,
                inner.centerX() + barWidth / 2f, middle, 0xFF56321F.toInt(), 0xFF21120C.toInt(), Shader.TileMode.CLAMP)
            canvas.drawRect(inner.centerX() - barWidth / 2f, inner.top, inner.centerX() + barWidth / 2f, inner.bottom, p)
            p.shader = null
            p.style = Paint.Style.STROKE
            p.strokeWidth = 1.5f
            p.color = 0xFFB17C4A.toInt()
            canvas.drawRect(inner.centerX() - barWidth / 2f, inner.top, inner.centerX() + barWidth / 2f, inner.bottom, p)
            p.style = Paint.Style.FILL
            drawDice(canvas, inner.centerX(), middle)
            drawMovingChecker(canvas)

        }

        private fun drawOffTray(c: Canvas, area: RectF, stored: Int, light: Boolean, highlight: Boolean = false) {
            p.shader = LinearGradient(area.left, area.top, area.right, area.bottom,
                0xFF4A3425.toInt(), 0xFF211B16.toInt(), Shader.TileMode.CLAMP)
            c.drawRoundRect(area, dp(7).toFloat(), dp(7).toFloat(), p)
            p.shader = null
            p.style = Paint.Style.STROKE
            p.strokeWidth = dp(1).toFloat()
            p.color = 0xFFB18A5B.toInt()
            c.drawRoundRect(area, dp(7).toFloat(), dp(7).toFloat(), p)
            p.style = Paint.Style.FILL
            if (highlight) {
                p.color = 0x55FFD45C
                c.drawRoundRect(RectF(area.left + dp(2), area.top + dp(2), area.right - dp(2), area.bottom - dp(2)),
                    dp(6).toFloat(), dp(6).toFloat(), p)
                p.color = 0xFFFFD66E.toInt()
                p.style = Paint.Style.STROKE
                p.strokeWidth = dp(3).toFloat()
                c.drawRoundRect(area, dp(7).toFloat(), dp(7).toFloat(), p)
                p.style = Paint.Style.FILL
            }

            val visible = stored.coerceAtMost(15)
            // Шашки показаны с торца: каждая выглядит как тонкий диск,
            // а диски плотно лежат один над другим в одной вертикальной стопке.
            val radius = min(pointWidth * 0.39f, height * 0.075f).coerceAtLeast(dp(7).toFloat())
            // Шашки лежат плотной вертикальной стопкой на ребре:
            // увеличены ширина и толщина, чтобы ребро было отчётливо видно.
            val chipLength = min(radius * 2.15f, area.width() * 0.92f).coerceAtLeast(dp(6).toFloat())
            val chipThickness = max(dp(4).toFloat(), radius * 0.56f)
            val stackStep = chipThickness * 0.82f
            val availableStep = if (visible > 1)
                (area.height() - chipThickness) / (visible - 1) else stackStep
            val overlapStep = min(stackStep, availableStep.coerceAtLeast(chipThickness * 0.55f))
            val total = (visible - 1).coerceAtLeast(0) * overlapStep
            val startY = area.centerY() - total / 2f

            for (i in 0 until visible) {
                val cy = startY + i * overlapStep
                val chip = RectF(
                    area.centerX() - chipLength / 2f, cy - chipThickness / 2f,
                    area.centerX() + chipLength / 2f, cy + chipThickness / 2f
                )
                val corner = chipThickness / 2f
                p.setShadowLayer(dp(2).toFloat(), dp(1).toFloat(), dp(1).toFloat(), 0xAA000000.toInt())
                p.shader = LinearGradient(chip.left, chip.top, chip.left, chip.bottom,
                    if (light) 0xFFFFF8E8.toInt() else 0xFF75503C.toInt(),
                    if (light) 0xFFB78A52.toInt() else 0xFF21130D.toInt(), Shader.TileMode.CLAMP)
                c.drawRoundRect(chip, corner, corner, p)
                p.clearShadowLayer()
                p.shader = null
                p.style = Paint.Style.STROKE
                p.strokeWidth = max(1f, dp(1).toFloat())
                p.color = if (light) 0xFF8B5D35.toInt() else 0xFFC29A62.toInt()
                c.drawRoundRect(chip, corner, corner, p)
                // Светлая узкая кромка подчёркивает каждую шашку, стоящую на ребре.
                p.strokeWidth = max(1f, dp(1).toFloat())
                p.color = if (light) 0xFFFFE7B5.toInt() else 0xFFE0B77C.toInt()
                c.drawLine(chip.left + corner, chip.top + dp(1).toFloat(),
                    chip.right - corner, chip.top + dp(1).toFloat(), p)
                p.style = Paint.Style.FILL
                // Узкая светлая грань подчёркивает толщину каждой отдельной шашки.
                p.color = if (light) 0xFFFFFDF4.toInt() else 0xFFB9B0A4.toInt()
                c.drawLine(chip.left + corner, chip.top + dp(1).toFloat(),
                    chip.right - corner, chip.top + dp(1).toFloat(), p)
                p.color = if (light) 0xFF9A6B3C.toInt() else 0xFF160D09.toInt()
                c.drawLine(chip.left + corner, chip.bottom - dp(1).toFloat(),
                    chip.right - corner, chip.bottom - dp(1).toFloat(), p)
            }

            p.color = 0xFFF1E5CF.toInt()
            p.textAlign = Paint.Align.CENTER
            p.textSize = dp(10).toFloat()
            p.typeface = Typeface.create("sans-serif", Typeface.BOLD)
            c.drawText(stored.toString(), area.centerX(), area.bottom - dp(5).toFloat(), p)
            p.textAlign = Paint.Align.LEFT
        }

        private fun drawWoodGrain(c: Canvas, area: RectF) {
            val grainCount = 34
            for (i in 0 until grainCount) {
                val y = area.top + 5f + i * (area.height() - 10f) / grainCount
                val path = Path().apply {
                    moveTo(area.left + 5f, y)
                    for (step in 1..12) {
                        val x = area.left + 5f + (area.width() - 10f) * step / 12f
                        val wave = (sin((step * 0.72 + i * 0.31)) * (1.2f + (i % 4) * 0.45f)).toFloat()
                        lineTo(x, y + wave)
                    }
                }
                p.color = if (i % 4 == 0) 0x557A4828 else 0x3D5A321D
                p.strokeWidth = if (i % 5 == 0) 1.6f else 0.8f
                p.style = Paint.Style.STROKE
                c.drawPath(path, p)
            }
            p.style = Paint.Style.FILL
        }

        private fun drawMovingChecker(c: Canvas) {
            val from = movingFrom ?: return
            val to = movingTo ?: return
            val t = movingProgress
            val x = from.x + (to.x - from.x) * t
            val baseY = from.y + (to.y - from.y) * t
            // Быстрый точный ход: шашка скользит по прямой без подброса.
            val y = baseY
            val radius = min(pointWidth * 0.39f, height * 0.075f).coerceAtLeast(7f)
            val light = movingSide == Side.WHITE
            p.setShadowLayer(9f, 2f, 7f, 0xDD000000.toInt())
            p.shader = LinearGradient(x - radius, y - radius * 0.3f, x + radius, y + radius,
                if (light) 0xFFFFF1D2.toInt() else 0xFF493027.toInt(),
                if (light) 0xFFD6B77F.toInt() else 0xFF160D09.toInt(), Shader.TileMode.CLAMP)
            c.drawOval(RectF(x - radius, y - radius * 0.45f, x + radius, y + radius), p)
            p.clearShadowLayer()
            p.shader = null
            p.shader = LinearGradient(x - radius, y - radius, x + radius, y + radius,
                if (light) 0xFFFFF8E8.toInt() else 0xFF624031.toInt(),
                if (light) 0xFFE0C28A.toInt() else 0xFF1C100B.toInt(), Shader.TileMode.CLAMP)
            c.drawCircle(x, y, radius - 1f, p)
            p.shader = null
            drawCheckerTexture(c, x, y, radius, light)
            p.color = if (light) 0xFF8B5D35.toInt() else 0xFFC29A62.toInt()
            p.style = Paint.Style.STROKE
            p.strokeWidth = max(2f, radius * 0.11f)
            c.drawCircle(x, y, radius - 1f, p)
            p.style = Paint.Style.FILL
        }

        private fun drawPoint(c: Canvas, x: Float, y1: Float, y2: Float, col: Int, index: Int, upper: Boolean) {
            // Верхний ряд смотрит вершинами к центру вниз, нижний — к центру вверх.
            val path = Path()
            if (upper) {
                path.moveTo(x + 2f, y1)
                path.lineTo(x + pointWidth - 2f, y1)
                path.lineTo(x + pointWidth / 2f, y2)
            } else {
                path.moveTo(x + 2f, y2)
                path.lineTo(x + pointWidth - 2f, y2)
                path.lineTo(x + pointWidth / 2f, y1)
            }
            path.close()

            p.setShadowLayer(4f, 1f, 2f, 0x99000000.toInt())
            p.color = 0xFF28170F.toInt()
            c.drawPath(path, p)
            p.clearShadowLayer()
            p.shader = LinearGradient(x, min(y1, y2), x + pointWidth, max(y1, y2),
                intArrayOf(
                    if (col % 2 == 0) 0xFF9C543B.toInt() else 0xFFE5D4B4.toInt(),
                    if (col % 2 == 0) 0xFF663A2D.toInt() else 0xFFBBA27B.toInt()
                ), null, Shader.TileMode.CLAMP)
            p.style = Paint.Style.FILL
            c.drawPath(path, p)
            p.shader = null
            p.style = Paint.Style.STROKE
            p.strokeWidth = 1f
            p.color = 0x557A4A2D
            c.drawPath(path, p)
            p.style = Paint.Style.FILL

            // Подсвечиваем только допустимые пункты назначения, не выбранную шашку.
            if (index in legalTargets) {
                p.color = 0x99F6D65F.toInt()
                c.drawPath(path, p)
                p.color = 0xFFFFF0B0.toInt()
                p.style = Paint.Style.STROKE
                p.strokeWidth = 2.5f
                c.drawPath(path, p)
                p.style = Paint.Style.FILL
            }
        }

        private fun drawCheckerTexture(c: Canvas, cx: Float, cy: Float, radius: Float, light: Boolean) {
            // Один крупный круг по центру фишки, хорошо заметный на её поверхности.
            p.style = Paint.Style.STROKE
            p.strokeCap = Paint.Cap.ROUND
            p.strokeWidth = max(1.8f, radius * 0.075f)
            p.color = if (light) 0xFF9A7446.toInt() else 0xFFD8C5A8.toInt()
            c.drawCircle(cx, cy, radius * 0.42f, p)
            p.style = Paint.Style.FILL
        }

        private fun drawStack(c: Canvas, index: Int, cx: Float, edge: Float, upper: Boolean) {
            val pointValue = if (movingFrom != null) animationPoints[index] else game.points[index]
            val boardCount = kotlin.math.abs(pointValue)
            val count = (boardCount - if (movingFrom != null && movingFromIndex == index) 1 else 0).coerceAtLeast(0)
            if (count == 0) return
            val radius = min(pointWidth * 0.39f, height * 0.075f).coerceAtLeast(7f)
            val step = min(radius * 1.5f, (middle - topEdge - 22f) / 5.2f)
            for (i in 0 until min(count, 5)) {
                val cy = if (upper) edge + radius + i * step else edge - radius - i * step
                val light = pointValue > 0
                // Выраженная боковая стенка, нижняя фаска и полированная верхняя поверхность.
                p.setShadowLayer(dp(4).toFloat(), dp(1).toFloat(), dp(3).toFloat(), 0xAA000000.toInt())
                p.shader = LinearGradient(cx - radius, cy - radius * 0.25f, cx + radius * 0.35f, cy + radius,
                    if (light) 0xFFE8D3A9.toInt() else 0xFF493024.toInt(),
                    if (light) 0xFFB58A55.toInt() else 0xFF21140E.toInt(), Shader.TileMode.CLAMP)
                c.drawOval(RectF(cx - radius, cy - radius * 0.48f, cx + radius, cy + radius * 1.02f), p)
                p.clearShadowLayer()
                p.shader = null
                p.shader = LinearGradient(cx - radius * 0.65f, cy - radius, cx + radius, cy + radius,
                    if (light) 0xFFE9D5B0.toInt() else 0xFF513729.toInt(),
                    if (light) 0xFFD0B17D.toInt() else 0xFF302017.toInt(), Shader.TileMode.CLAMP)
                c.drawCircle(cx, cy, radius - 1f, p)
                p.shader = null
                p.color = if (light) 0xFF8B5D35.toInt() else 0xFFC29A62.toInt()
                p.style = Paint.Style.STROKE
                p.strokeWidth = max(2f, radius * 0.11f)
                c.drawCircle(cx, cy, radius - 1f, p)
                // Матовая поверхность: убираем пластиковый блик, оставляем тонкую естественную фаску.
                p.color = if (light) 0x66FFF0D0 else 0x667B5A43
                p.strokeWidth = max(1f, radius * 0.025f)
                c.drawArc(RectF(cx - radius * 0.84f, cy - radius * 0.84f, cx + radius * 0.84f, cy + radius * 0.84f),
                    205f, 105f, false, p)
                p.shader = null
                drawCheckerTexture(c, cx, cy, radius, light)
                if (index == selected) {
                    p.style = Paint.Style.STROKE
                    p.strokeWidth = max(dp(3).toFloat(), radius * 0.13f)
                    p.color = 0xFFFFD45C.toInt()
                    c.drawCircle(cx, cy, radius + dp(2), p)
                    p.style = Paint.Style.FILL
                }
                if (i == 4 && count > 5) {
                    p.color = if (game.points[index] > 0) Color.BLACK else Color.WHITE
                    p.textSize = 12f * resources.displayMetrics.density
                    c.drawText(count.toString(), cx - 5f, cy + 4f, p)
                }
            }
        }

        private fun drawDice(c: Canvas, cx: Float, cy: Float) {
            val size = min(width * 0.068f, height * 0.14f).coerceAtLeast(dp(38).toFloat())
            val visibleDice = if (isDiceAnimating) diceAnimationValues
                else if (game.dice.isNotEmpty()) game.lastRolledDice.take(2) else emptyList()
            val shown = if (visibleDice.isEmpty()) listOf(-1, -1) else visibleDice.take(2)
            val gap = size * 0.20f
            for (i in shown.indices) {
                val y = cy + (i - 0.5f) * (size + gap)
                c.save()
                c.translate(cx, y)
                c.rotate(diceRotation * (if (i == 0) 1f else -1f))
                c.scale(diceScale * diceFlipScaleX, diceScale)
                val rect = RectF(-size / 2f, -size / 2f, size / 2f, size / 2f)

                // Нижний тёмный кант имитирует толщину кубика, верхняя грань — полированный пластик.
                p.color = 0xFF8F806A.toInt()
                c.drawRoundRect(RectF(rect.left + 2f, rect.top + 5f, rect.right + 2f, rect.bottom + 5f),
                    size * 0.19f, size * 0.19f, p)
                p.setShadowLayer(9f, 3f, 6f, 0xCC000000.toInt())
                p.shader = LinearGradient(-size / 2f, -size / 2f, size / 2f, size / 2f,
                    0xFFFFFFFF.toInt(), 0xFFD8D0C2.toInt(), Shader.TileMode.CLAMP)
                c.drawRoundRect(rect, size * 0.19f, size * 0.19f, p)
                p.clearShadowLayer()
                p.shader = null
                p.color = 0xFFB8A88F.toInt()
                p.style = Paint.Style.STROKE
                p.strokeWidth = 1.8f
                c.drawRoundRect(rect, size * 0.19f, size * 0.19f, p)
                p.color = 0xAAFFFFFF.toInt()
                p.strokeWidth = max(1f, size * 0.025f)
                c.drawLine(-size * 0.28f, -size * 0.36f, size * 0.20f, -size * 0.36f, p)
                p.style = Paint.Style.FILL

                if (shown[i] > 0) {
                    val d = size * 0.23f
                    val positions = when (shown[i]) {
                        1 -> listOf(0f to 0f)
                        2 -> listOf(-d to -d, d to d)
                        3 -> listOf(-d to -d, 0f to 0f, d to d)
                        4 -> listOf(-d to -d, d to -d, -d to d, d to d)
                        5 -> listOf(-d to -d, d to -d, 0f to 0f, -d to d, d to d)
                        else -> listOf(-d to -d, d to -d, -d to 0f, d to 0f, -d to d, d to d)
                    }
                    p.color = 0xFF4A3020.toInt()
                    for ((px, py) in positions) {
                        c.drawCircle(px, py, size * 0.065f, p)
                    }
                }
                c.restore()
            }

        }
        override fun onTouchEvent(event: MotionEvent): Boolean {
            if (event.action != MotionEvent.ACTION_UP || game.gameOver ||
                (!trainingMode && !game.whiteTurn)) return true
            if (isDiceAnimating || movingFrom != null) return true
            if (game.dice.isEmpty()) {
                if (game.awaitingOpeningRoll) {
                    rollForPlayer()
                } else if (trainingMode) {
                    game.roll()
                    playDice()
                    startDiceRoll()
                    refreshBoard()
                }
                return true
            }
            val humanSide = game.currentSide()
            val col = if (event.x >= leftStart && event.x < leftStart + pointWidth * 6f) {
                ((event.x - leftStart) / pointWidth).toInt().coerceIn(0, 5)
            } else if (event.x >= rightStart && event.x < rightStart + pointWidth * 6f) {
                6 + ((event.x - rightStart) / pointWidth).toInt().coerceIn(0, 5)
            } else {
                // Касание желоба обрабатывается отдельно ниже.
                -1
            }
            // Центр игрового поля — middle, а не половина высоты View:
            // так верх/низ определяются по той же геометрии, что и при отрисовке.
            val upperPoint = event.y < middle
            val index = if (col >= 0) {
                if (upperPoint) 11 - col else 12 + col
            } else -1

            // Сначала проверяем повторное касание выбранного пункта.
            // Оно снимает выделение до обработки желоба и любых правил хода.
            if (index >= 0 && selected == index) {
                selected = -1
                legalTargets = emptySet()
                invalidate()
                refreshBoard()
                return true
            }

            // Белые снимаются справа, чёрные — слева.
            val offTrayTouched = if (humanSide == Side.WHITE) {
                rightOffHitArea.contains(event.x, event.y) || rightGutter.contains(event.x, event.y)
            } else {
                leftGutter.contains(event.x, event.y)
            }
            if (selected >= 0 && offTrayTouched) {
                val path = game.legalMovePath(selected, -1)
                if (path.isNotEmpty()) {
                    ensureTrainingTurnStarted()
                    val wasWhiteTurn = game.whiteTurn
                    if (game.moveTo(selected, -1)) {
                        recordTrainingMove(path, wasWhiteTurn)
                        animateMovePath(path, humanSide)
                        selected = -1
                        legalTargets = emptySet()
                        finishIfNeeded()
                        if (!trainingMode && !game.whiteTurn && !game.gameOver) runBotTurn()
                        invalidate()
                        refreshBoard()
                    }
                }
                return true
            }
            if (index < 0) return true

            // Пока шашка выбрана, другая своя шашка не может перехватить выбор.
            // Сначала нужно снять выделение повторным тапом по исходной шашке.
            // При этом занятая своя точка остаётся допустимой целью хода,
            // если движок включил её в список legalTargets.
            if (selected >= 0 && index in legalTargets) {
                val path = game.legalMovePath(selected, index)
                if (path.isNotEmpty()) {
                    ensureTrainingTurnStarted()
                    val wasWhiteTurn = game.whiteTurn
                    if (game.moveTo(selected, index)) {
                        recordTrainingMove(path, humanSide, wasWhiteTurn)
                        animateMovePath(path, humanSide)
                        selected = -1
                        legalTargets = emptySet()
                        finishIfNeeded()
                        if (!trainingMode && !game.whiteTurn && !game.gameOver) runBotTurn()
                    }
                }
            } else if (selected >= 0) {
                // Другая своя занятая точка не меняет выбранную шашку.
                // Для выбора другой сначала отменяем выделение первой.
                if (game.points[index] <= 0) {
                    // Нажатие на пустую/чужую точку не отменяет выбор:
                    // просто оставляем выделение и ждём корректную цель.
                }
            } else if (game.points[index] * humanSide.sign > 0) {
                selected = index
                legalTargets = game.legalDestinations(selected).filter { it != selected }.toSet()
            }
            invalidate()
            refreshBoard()
            return true
        }
    }
}
