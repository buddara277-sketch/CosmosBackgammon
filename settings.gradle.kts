pluginManagement { repositories { google(); mavenCentral(); gradlePluginPortal() } }
dependencyResolutionManagement { repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS); repositories { google(); mavenCentral() } }
rootProject.name = "CosmosBackgammon"
include(":app")
include(":megaTeacherBridge")
project(":megaTeacherBridge").projectDir = file("tools/cosmos_mega_teacher/kotlin-bridge")
