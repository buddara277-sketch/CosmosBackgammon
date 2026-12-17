plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "ru.cosmosa27.backgammon"
    compileSdk = 35

    defaultConfig {
        applicationId = "ru.cosmosa27.backgammon"
        minSdk = 23
        targetSdk = 35
        versionCode = 3
        versionName = "1.2"
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
}

tasks.withType<org.gradle.api.tasks.testing.Test>().configureEach {
    testLogging {
        showStandardStreams = true
    }

    // Forward opt-in neural lab flags from the Gradle process to the forked test JVM.
    listOf(
        "cosmos.neural.selfplay.games",
        "cosmos.neural.selfplay.seed",
        "cosmos.neural.selfplay.epochs",
        "cosmos.neural.selfplay.maxTurns",
        "cosmos.neural.tournament.games",
        "cosmos.neural.tournament.seed",
        "cosmos.neural.tournament.maxTurns",
        "cosmos.neural128.games",
        "cosmos.neural128.teacher",
        "cosmos.neural128.validation",
        "cosmos.neural128.epochs",
        "cosmos.neural128.seed",
        "cosmos.neural128.maxTurns",
        "cosmos.neural128.initialSnapshot",
        "cosmos.neural128.v3.games",
        "cosmos.neural128.v3.seed",
        "cosmos.neural128.v4.games",
        "cosmos.neural128.v4.seed",
        "cosmos.neural128.v5.games",
        "cosmos.neural128.v5.seed",
        "cosmos.neural128.strategic.games",
        "cosmos.neural128.strategic.seed",
        "cosmos.neural128.strategic.maxTurns",
        "cosmos.neural128.v6.games",
        "cosmos.neural128.v6.seed",
        "cosmos.neural128.curve.games",
        "cosmos.neural128.curve.seed",
        "cosmos.neural128.v6topup.games",
        "cosmos.neural128.v6topup.seed",
        "cosmos.neural128.depth2.games",
        "cosmos.neural128.depth2.seed",
        "cosmos.neural128.depth2.snapshot",
        "cosmos.neural128.depth2.maxTurns",
        "cosmos.neural128.v5depth2.games",
        "cosmos.neural128.v5depth2.seed",
        "cosmos.neural128.v5depth2.initialSnapshot",
        "cosmos.neural128.v5depth2.maxTurns",
        "cosmos.neural128.v5depth2.strategicFeatures",
        "cosmos.neural128.v5depth2.matchGames",
        "cosmos.neural128.v5depth2.matchSeed",
        "cosmos.neural128.v5depth2.matchShard",
        "cosmos.neural128.v5depth2.newSnapshot",
        "cosmos.neural128.v5depth2.oldSnapshot",
        "cosmos.neural128.v5depth2.matchMaxTurns",
        "cosmos.neural128.champion.games",
        "cosmos.neural128.champion.seed",
        "cosmos.neural128.champion.checkpoints",
        "cosmos.neural128.champion.maxTurns",
        "cosmos.neural128.v0.games",
        "cosmos.neural128.v0.seed",
        "cosmos.neural128.v0.maxTurns",
        "cosmos.alice.dataset.positions",
        "cosmos.alice.dataset.seed",
        "cosmos.alice.dataset.maxGames",
        "cosmos.alice.dataset.maxTurns",
        "cosmos.alice.dataset.sampleEvery",
        "cosmos.alice.dataset.teacherPlies",
        "cosmos.mega.teacher.dataset.positions",
        "cosmos.mega.teacher.dataset.seed",
        "cosmos.mega.teacher.dataset.maxGames",
        "cosmos.mega.teacher.dataset.maxTurns",
        "cosmos.mega.teacher.dataset.sampleEvery",
        "cosmos.mega.teacher.dataset.maxSamplesPerPhase",
        "cosmos.mega.teacher.dataset.mixedDifficulty",
        "cosmos.mega.teacher.dataset.sourceReference",
        "cosmos.mega.teacher.dataset.engineVersion",
        "cosmos.mega.teacher.dataset.sourceCommit",
        "cosmos.nardeai.student.dataset.positions",
        "cosmos.nardeai.student.dataset.seed",
        "cosmos.nardeai.student.dataset.maxGames",
        "cosmos.nardeai.student.dataset.maxTurns",
        "cosmos.nardeai.student.dataset.sampleEvery",
        "cosmos.four.tournament.pairs",
        "cosmos.four.tournament.seed",
        "cosmos.four.tournament.maxTurns",
        "cosmos.bot.benchmark.pairs",
        "cosmos.bot.benchmark.levels"
    ).forEach { key ->
        System.getProperty(key)?.let { systemProperty(key, it) }
    }
}
