import readline from "node:readline";
import { Game, GameType } from "long-nardy-engine";

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });

function compare(line) {
  const [
    pointsText, whiteOffText, blackOffText, side, diceText,
    headMovesText, allowTwoText, expectedText, chosenText
  ] = line.split("|");

  const points = pointsText.split(",").map(Number);
  if (points.length !== 24) throw new Error("Expected 24 board points");
  const whiteOff = Number(whiteOffText);
  const blackOff = Number(blackOffText);
  const dice = diceText.split(",").map(Number);
  const headMoves = Number(headMovesText);
  const allowTwoFromHead = allowTwoText === "1";
  const isWhite = side === "WHITE";
  const head = isWhite ? 0 : 12;

  // The npm engine stores each player's checkers in their own head-relative
  // coordinate system. Convert the Cosmos global 24-point board accordingly.
  const whiteBoard = Array(24).fill(0);
  const blackBoard = Array(24).fill(0);
  for (let point = 0; point < 24; point++) {
    const whiteProgress = point;
    const blackProgress = (point - 12 + 24) % 24;
    if (points[point] > 0) whiteBoard[whiteProgress] = points[point];
    if (points[point] < 0) blackBoard[blackProgress] = -points[point];
  }

  const remainingMoves = dice.length === 4 ? [...dice] : [...dice];
  const game = Game.ImportGame({
    player1: { isFirst: true },
    player2: { isFirst: false },
    board: { whiteBoard, blackBoard },
    ended: false,
    gameType: GameType.LongNardy,
    moveState: {
      isPlayerWhite: isWhite,
      moveNumber: allowTwoFromHead ? 1 : 3,
      dices: [dice[0], dice.length === 4 ? dice[0] : dice[1]],
      doneMoves: Array.from({ length: headMoves }, () => [0, 0]),
      remainingMoves,
      isEnded: false
    }
  });

  const possible = game.GetPossibleMoves();
  const oracle = new Set();
  for (const [fromText, destinations] of Object.entries(possible)) {
    const from = Number(fromText);
    for (const destination of destinations) {
      const die = destination - from;
      if (!dice.includes(die)) continue; // Ignore compressed multi-die endpoints.
      const globalFrom = (head + from) % 24;
      const globalTo = from + die >= 24 ? -1 : (head + from + die) % 24;
      oracle.add(`${globalFrom},${globalTo},${die}`);
    }
  }

  const expected = new Set(expectedText ? expectedText.split(";") : []);
  const chosen = chosenText || "";
  const missing = [...expected].filter(move => !oracle.has(move));
  const extra = [...oracle].filter(move => !expected.has(move));
  if (missing.length || extra.length || (chosen && !oracle.has(chosen))) {
    return JSON.stringify({
      status: "MISMATCH",
      side,
      dice,
      missingFromOracle: missing,
      extraInOracle: extra,
      bot5ChoiceRejected: chosen && !oracle.has(chosen) ? chosen : null
    });
  }
  return "OK";
}

for await (const line of rl) {
  if (!line.trim()) continue;
  try {
    console.log(compare(line));
  } catch (error) {
    console.log(JSON.stringify({ status: "ERROR", message: String(error) }));
  }
}
