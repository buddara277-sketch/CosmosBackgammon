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
            "ru/cosmosa27/backgammon/MegaTeacherGameLogExporter.kt",
            "ru/cosmosa27/backgammon/TeacherExporterCompileStubs.kt",
            "ru/cosmosa27/backgammon/MegaTeacherExporterContractTest.kt"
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
