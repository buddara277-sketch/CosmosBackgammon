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
        "cosmos.neural.selfplay.teacherLimit",
        "cosmos.neural.selfplay.teacherBudgetMs",
        "cosmos.neural.tournament.games",
        "cosmos.neural.tournament.seed",
        "cosmos.neural.tournament.maxTurns",
        "cosmos.bot.benchmark.pairs",
        "cosmos.bot.benchmark.levels"
    ).forEach { key ->
        System.getProperty(key)?.let { systemProperty(key, it) }
    }
}
