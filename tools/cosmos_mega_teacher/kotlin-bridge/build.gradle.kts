plugins {
    id("org.jetbrains.kotlin.jvm")
    application
}

kotlin {
    jvmToolchain(17)
    sourceSets.named("main") {
        kotlin.srcDir("../../../app/src/main/java")
        kotlin.include(
            "ru/cosmosa27/backgammon/Game.kt",
            "ru/cosmosa27/backgammon/Rules.kt",
            "ru/cosmosa27/backgammon/ExpertSearch.kt",
            "ru/cosmosa27/backgammon/TeacherDatasetExporter.kt",
            "ru/cosmosa27/backgammon/ExpertSearchBridge.kt",
            "ru/cosmosa27/backgammon/TeacherExporterCompileStubs.kt",
            "ru/cosmosa27/backgammon/MegaTeacherExporterContractTest.kt",
            "ru/cosmosa27/backgammon/PositionValueEvaluator.kt",
            "ru/cosmosa27/backgammon/AliceEnsembleEvaluator.kt",
            "ru/cosmosa27/backgammon/NeuralExpectiminimax.kt",
            "ru/cosmosa27/backgammon/MegaTeacherGameLogExporter.kt",
            "ru/cosmosa27/backgammon/MegaTeacherActionRanker.kt",
            "ru/cosmosa27/backgammon/StrategicPositionFeatures.kt",
            "ru/cosmosa27/backgammon/MegaTeacherActionRankerContractTest.kt"
        )
    }
}

application {
    mainClass.set("ru.cosmosa27.backgammon.ExpertSearchBridgeKt")
}

tasks.withType<JavaExec>().configureEach {
    standardInput = System.`in`
}


tasks.register<JavaExec>("runExporterContractTest") {
    group = "verification"
    description = "Runs deterministic JSONL exporter contract checks without starting a game."
    classpath = sourceSets.main.get().runtimeClasspath
    mainClass.set("ru.cosmosa27.backgammon.MegaTeacherExporterContractTestKt")
}


tasks.register<JavaExec>("runMegaTeacherRankerContractTest") {
    group = "verification"
    description = "Checks portable Mega Teacher inference and state-action feature encoding without running games."
    classpath = sourceSets.main.get().runtimeClasspath
    mainClass.set("ru.cosmosa27.backgammon.MegaTeacherActionRankerContractTestKt")
    workingDir = rootProject.projectDir
    listOf(
        "cosmos.mega.teacher.ranker.snapshot",
        "cosmos.mega.teacher.ranker.expectedPlanId",
        "cosmos.mega.teacher.ranker.expectedTrainingDataSha256"
    ).forEach { key ->
        System.getProperty(key)?.let { systemProperty(key, it) }
    }
}
