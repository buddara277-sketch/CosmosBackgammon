# Cosmos Backgammon

Offline Android game of long backgammon against an AI opponent.

## Features
- Classic wooden board; player is always White and sits at the top.
- Five AI difficulty levels.
- Long-backgammon move validation, dice, head-entry and bearing-off rules.
- Local match history (wins, losses and win rate).
- Dice and checker sound effects generated locally; no network or account required.

## Build
Open this project in Android Studio (Giraffe or newer), let Gradle sync, then run the `app` configuration.

To build an APK locally:

```bash
gradle assembleDebug
```

The GitHub Actions workflow also builds a debug APK on every push and makes it available as a workflow artifact.

## Project status
The first playable implementation is being assembled. Rules and AI are kept offline and self-contained.
