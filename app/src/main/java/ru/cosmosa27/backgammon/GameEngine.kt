package ru.cosmosa27.backgammon

import kotlin.random.Random

data class Move(val from:Int, val to:Int, val die:Int)

class GameEngine {
    // White moves clockwise from point 0 to 23; Black moves in the opposite direction.
    val points = IntArray(24)
    var whiteBarredOff = 0
    var blackBarredOff = 0
    var dice = mutableListOf<Int>()
    var usedDice = mutableListOf<Int>()
    var whiteTurn = true
    var gameOver = false
    var lastMessage = "Бросьте кубики"
    var difficulty = 3
    private var headMoves = 0

    init { reset() }
    fun reset() {
        points.fill(0); points[0] = 15; points[12] = -15
        whiteBarredOff=0; blackBarredOff=0; dice.clear(); usedDice.clear()
        whiteTurn=true; gameOver=false; headMoves=0; lastMessage="Ваш ход — белые"
    }
    fun openingRoll() {\n        if (gameOver || dice.isNotEmpty()) return\n        var a = Random.nextInt(1, 7)\n        var b = Random.nextInt(1, 7)\n        while (a == b) { a = Random.nextInt(1, 7); b = Random.nextInt(1, 7) }\n        whiteTurn = a > b\n        dice = mutableListOf(a, b)\n        usedDice.clear()\n        lastMessage = if (whiteTurn) "Первый ход за вами: $a против $b" else "Бот начинает: $b против $a"\n    }\n\n    fun roll() {
        if(gameOver || dice.isNotEmpty()) return
        val a=Random.nextInt(1,7); val b=Random.nextInt(1,7)
        dice=if(a==b) mutableListOf(a,a,a,a) else mutableListOf(a,b)
        usedDice.clear(); lastMessage="Кубики: $a и $b"
        if(legalMoves().isEmpty()) endTurn()
    }
    private fun home(side:Int,p:Int)=if(side==1) p in 18..23 else p in 0..5
    private fun count(side:Int)=points.sumOf { if(side==1) maxOf(0,it) else maxOf(0,-it) }
    private fun allInHome(side:Int)=(0..23).all { points[it]*side<=0 || home(side,it) }
    private fun farthest(side:Int,from:Int)=if(side==1) (18 until from).none { points[it]>0 } else (from+1..5).none { it in 0..23 && points[it]<0 }

    fun legalMoves():List<Move> {
        val side=if(whiteTurn) 1 else -1
        val result=mutableListOf<Move>()
        for(die in dice.distinct()) {
            for(from in 0..23) {
                if(points[from]*side<=0) continue
                val head=if(side==1) 0 else 12
                if(from==head && headMoves >= if(dice.size==4) 2 else 1) continue
                val to=from+side*die
                if(to !in 0..23) {
                    if(allInHome(side) && farthest(side,from)) result.add(Move(from,-1,die))
                } else if(points[to]*side>=0) result.add(Move(from,to,die))
            }
        }
        return result
    }
    fun move(from:Int,to:Int):Boolean {
        val m=legalMoves().firstOrNull { it.from==from && it.to==to } ?: return false
        apply(m)
        if(count(if(whiteTurn) 1 else -1)==0) {
            gameOver=true; lastMessage=if(whiteTurn) "Победа! Вы выиграли" else "Бот выиграл"; return true
        }
        if(dice.isEmpty() || legalMoves().isEmpty()) endTurn() else lastMessage="Сделайте следующий ход"
        return true
    }
    private fun apply(m:Move) {
        val side=if(whiteTurn) 1 else -1
        points[m.from]-=side
        if(m.to==-1) { if(side==1) whiteBarredOff++ else blackBarredOff++ } else points[m.to]+=side
        if(m.from==(if(side==1) 0 else 12)) headMoves++
        usedDice.add(m.die); dice.remove(m.die)
    }
    private fun endTurn() {
        dice.clear();usedDice.clear();whiteTurn=!whiteTurn;headMoves=0
        lastMessage=if(whiteTurn) "Ваш ход — белые. Бросьте кубики" else "Ход бота…"
    }
    fun botTurn() {
        if(gameOver || whiteTurn) return
        if(dice.isEmpty()) roll()
        var guard=0
        while(!gameOver && dice.isNotEmpty() && guard++<8) {
            val moves=legalMoves()
            if(moves.isEmpty()) { endTurn();break }
            val chosen=chooseBotMove(moves);apply(chosen)
            if(count(-1)==0) { gameOver=true;lastMessage="Бот выиграл";break }
        }
        if(!gameOver && dice.isNotEmpty()) endTurn()
    }
    private fun chooseBotMove(moves:List<Move>):Move {
        if(difficulty==1) return moves.random()
        fun positionValue(board:IntArray):Double {
            var pipProgress=0.0
            var occupied=0
            var homeCheckers=0
            var madePoints=0
            for(i in 0..23) {
                val n=maxOf(0,-board[i])
                if(n>0) {
                    occupied++
                    pipProgress += n*(12-i).toDouble()
                    if(i in 0..5) homeCheckers += n
                    if(n>=2) madePoints++
                }
            }
            return when(difficulty) {
                2 -> pipProgress
                3 -> pipProgress + homeCheckers*1.8 + occupied*0.25
                4 -> pipProgress + homeCheckers*2.8 + madePoints*1.4 + occupied*0.35
                else -> pipProgress + homeCheckers*3.2 + madePoints*2.0 + occupied*0.5
            }
        }
        fun value(m:Move):Double {
            val next=points.copyOf()
            next[m.from]++
            if(m.to>=0) next[m.to]--
            val bearingOff=if(m.to==-1) 100.0 else 0.0
            val noise=Random.nextDouble()*when(difficulty){2->3.0;3->1.2;4->0.35;else->0.08}
            return positionValue(next)+bearingOff+noise
        }
        return moves.maxBy { value(it) }
    }
}
